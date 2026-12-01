"""Tests for the two-node shadow runtime (observer, predictions, B / C)."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from src import config
from src import two_node_model as tn
from src import two_node_shadow as tns

P = tn.TwoNodeParams()


class FakeManager:
    def __init__(self, state_file):
        self.state_file = str(state_file)
        self.operational = {}

    def get_operational_state(self):
        return dict(self.operational)

    def update_operational_state(self, **kw):
        self.operational.update(kw)


class FakeHA:
    def __init__(self, states):
        self.states = states
        self.published = {}

    def get_state(self, entity_id, states_cache=None, is_binary=False):
        v = self.states.get(entity_id)
        if is_binary:
            return v == "on"
        return v

    def set_state(self, entity_id, value, attributes, round_digits=None):
        self.published[entity_id] = (value, attributes)


@pytest.fixture(autouse=True)
def _cfg(monkeypatch):
    monkeypatch.setattr(config, "TWO_NODE_MODE", "shadow")
    monkeypatch.setattr(config, "TWO_NODE_HORIZON_HOURS", 12)
    monkeypatch.setattr(config, "TWO_NODE_DISTURBANCE_SIGMA_KW", 0.01)
    for k in ("CR", "CS", "R", "U", "GPV", "BL", "GFP", "Q0", "S0", "ETA"):
        monkeypatch.setattr(config, f"TWO_NODE_{k}", getattr(P, k.lower()))
    monkeypatch.setattr(config, "TWO_NODE_FLOW_LPM", 13.2)
    monkeypatch.setattr(config, "SUN_PROTECTION_ENTITY_ID", "binary_sensor.sun")
    monkeypatch.setattr(config, "THERMAL_POWER_ENTITY_ID", "sensor.pth")
    monkeypatch.setattr(config, "INDOOR_TEMP_ENTITY_ID", "sensor.rt")
    monkeypatch.setattr(config, "OUTDOOR_TEMP_ENTITY_ID", "sensor.at")
    monkeypatch.setattr(config, "ACTUAL_OUTLET_TEMP_ENTITY_ID", "sensor.vl")
    monkeypatch.setattr(config, "INLET_TEMP_ENTITY_ID", "sensor.rl")
    monkeypatch.setattr(config, "FLOW_RATE_ENTITY_ID", "input_number.flow")
    monkeypatch.setattr(config, "DHW_STATUS_ENTITY_ID", "binary_sensor.dhw")
    monkeypatch.setattr(config, "PV_POWER_ENTITY_ID", "sensor.pv")
    monkeypatch.setattr(config, "FIREPLACE_STATUS_ENTITY_ID", "binary_sensor.fp")


def meas(room, power, outlet, inlet, outdoor=0.0, dhw=False, pv_kw=0.0):
    return tns.Measurement(room=room, outdoor=outdoor, outlet=outlet, inlet=inlet,
                           power_kw=power, flow_lpm=13.2, pv_kw=pv_kw, sun=0.0,
                           fireplace=0.0, dhw=dhw)


def test_read_measurement_handles_dhw_defrost_and_units():
    states = {"sensor.rt": "22.1", "sensor.at": "-2", "sensor.vl": "29.0", "sensor.rl": "25.5",
              "sensor.pth": "-3500", "input_number.flow": "13.2", "sensor.pv": "1200",
              "binary_sensor.sun": "on", "binary_sensor.dhw": "off", "binary_sensor.fp": "off"}
    m = tns.read_measurement(FakeHA(states), {})
    assert m.power_kw == pytest.approx(-3.5)      # defrost stays negative
    assert m.pv_kw == pytest.approx(1.2) and m.sun == 1.0
    assert m.heating_floor
    states["binary_sensor.dhw"] = "on"; states["sensor.pth"] = "6000"
    m = tns.read_measurement(FakeHA(states), {})
    assert m.power_kw == 0.0 and not m.heating_floor   # DHW heat does not reach the screed


def test_observer_tracks_screed_from_power_and_room(tmp_path):
    """Synthetic house: the filter recovers the hidden screed temperature."""
    rt = tns.TwoNodeShadow(FakeManager(tmp_path / "s.json"))
    truth_r, truth_s = 22.0, 26.5
    now = 1_000_000.0
    rng = np.random.default_rng(0)
    for k in range(200):
        power = 3.5 if (k // 12) % 2 == 0 else 0.0     # HP cycles every 2 h
        heating = power > 0
        outlet = truth_s + power / P.kw if heating else truth_s
        m = meas(truth_r + rng.normal(0, 0.01), power, outlet,
                 truth_s - P.s0 if heating else None, outdoor=0.0)
        rt.observe(now, m, P)
        truth_r, truth_s = tn.step(P, truth_r, truth_s, 0.0, P.q0, power)
        now += 600.0
    x = rt.state["x"]
    assert x[1] == pytest.approx(float(tn.step(P, truth_r, truth_s, 0, P.q0, 0)[1]), abs=0.5)
    assert abs(x[2]) < 0.3


def test_observer_restarts_after_long_gap(tmp_path):
    rt = tns.TwoNodeShadow(FakeManager(tmp_path / "s.json"))
    assert rt.observe(0.0, meas(22.0, 3.0, 29.0, 25.0), P)["status"] == "restarted"
    assert rt.observe(600.0, meas(22.0, 3.0, 29.0, 25.0), P)["status"] == "ok"
    assert rt.observe(600.0 + 3 * 3600, meas(22.0, 3.0, 29.0, 25.0), P)["status"] == "restarted"
    assert rt.observe(100.0, meas(22.0, 3.0, 29.0, 25.0), P)["status"] == "restarted"  # clock back


def _steady_features(outdoor=0.0):
    f = {"outdoor_temp": outdoor, "pv_now_electrical": 0.0}
    for h in range(1, 13):
        f[f"temp_forecast_{h}h"] = outdoor
        f[f"pv_forecast_electrical_{h}h"] = 0.0
    return f


def _steady_runtime(tmp_path, target=22.3, outdoor=0.0):
    rt = tns.TwoNodeShadow(FakeManager(tmp_path / "s.json"), log_path=str(tmp_path / "log.jsonl"))
    ss = tn.steady_state(P, target, outdoor, P.q0)
    rt.state.update(t=0.0, x=[target, ss["slab"], 0.0], P=np.diag([1e-4, 0.01, 0.01]).tolist())
    return rt, ss


def test_controllers_hold_steady_state(tmp_path):
    rt, ss = _steady_runtime(tmp_path)
    m = meas(22.3, ss["power_kw"], ss["outlet"], ss["slab"] - P.s0)
    row = rt.plan(600.0, m, P, _steady_features(), ss["outlet"], 22.3, None, (20.0, 35.0))
    assert row["A"]["pred"]["4"]["p3b"] == pytest.approx(22.3, abs=0.01)
    assert row["B"]["outlet"] == pytest.approx(ss["outlet"], abs=0.3)
    assert row["C"]["outlet"] == pytest.approx(ss["outlet"], abs=0.2)
    assert row["C"]["power_kw"] == pytest.approx(ss["power_kw"], abs=0.1)


def test_cascade_raises_outlet_on_deficit_and_integrates(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TWO_NODE_CASCADE_TI_HOURS", 12.0)
    rt, ss = _steady_runtime(tmp_path)
    m = meas(22.0, ss["power_kw"], ss["outlet"], ss["slab"] - P.s0)
    c1 = rt.plan(600.0, m, P, _steady_features(), ss["outlet"], 22.3)["C"]
    c2 = rt.plan(1200.0, m, P, _steady_features(), ss["outlet"], 22.3)["C"]
    assert c1["outlet"] > ss["outlet"] + 0.5
    assert c2["integral_kh"] > c1["integral_kh"] >= 0.0


def test_cascade_switches_off_when_too_warm(tmp_path):
    rt, ss = _steady_runtime(tmp_path)
    m = meas(23.5, 0.0, 24.0, 24.0)
    c = rt.plan(600.0, m, P, _steady_features(), 26.0, 22.3)["C"]
    assert c["hp_off"] and c["power_kw"] == 0.0


def test_predictions_are_resolved_and_scored(tmp_path):
    rt, ss = _steady_runtime(tmp_path)
    legacy = lambda o: [22.3 + 0.01 * (i + 1) for i in range(24)]  # noqa: E731
    m = meas(22.3, ss["power_kw"], ss["outlet"], ss["slab"] - P.s0)
    rt.plan(0.0, m, P, _steady_features(), ss["outlet"], 22.3, legacy)
    for k in range(1, 8 * 6 + 2):
        rt._record_obs(k * 600.0, m)
        rt.resolve(k * 600.0)
    acc = rt.accuracy()
    assert acc["n_p3b_1h"] == 1 and acc["n_p3b_8h"] == 1
    assert acc["mae_p3b_4h"] == pytest.approx(0.0, abs=0.01)
    assert acc["mae_legacy_1h"] == pytest.approx(0.06, abs=1e-3)
    assert acc["n_legacy_8h"] == 0                       # beyond the legacy horizon
    rows = [json.loads(line) for line in open(tmp_path / "log.jsonl")]
    assert {r["type"] for r in rows} == {"cycle", "resolved"}


def test_log_lives_next_to_state_file(tmp_path):
    mgr = FakeManager(tmp_path / "sub" / "unified_thermal_state.json")
    assert tns.default_log_path(mgr) == os.path.join(str(tmp_path / "sub"), "two_node_log.jsonl")


def _ctx(tmp_path, mode="heating"):
    states = {"sensor.rt": "22.2", "sensor.at": "0", "sensor.vl": "29.0", "sensor.rl": "25.8",
              "sensor.pth": "3000", "input_number.flow": "13.2", "sensor.pv": "0",
              "binary_sensor.sun": "off", "binary_sensor.dhw": "off", "binary_sensor.fp": "off"}
    return SimpleNamespace(
        ha_client=FakeHA(states), all_states={}, state_manager=FakeManager(tmp_path / "unified_thermal_state.json"),
        climate_mode=mode, cycle_start_time=2_000_000.0, two_node_measurement=None,
        applied_outlet_temp=29.0, final_temp=29.0, target_indoor_temp=22.3,
        metadata={"target_temp_adjusted": 22.3}, features_dict=_steady_features(),
        wrapper=SimpleNamespace(_bias_sim=None),
    )


def test_route_steps_publish_sensors_and_persist(tmp_path):
    from src import cycle_routes

    tns._RUNTIMES.clear()
    ctx = _ctx(tmp_path)
    cycle_routes.step_two_node_observe(ctx)
    cycle_routes.step_two_node_shadow(ctx)
    pub = ctx.ha_client.published
    for key in ("slab", "pred", "b", "c"):
        assert cycle_routes.TWO_NODE_SENSORS[key] in pub
    slab_val, attrs = pub["sensor.ml_heating_two_node_slab_temp"]
    assert attrs["unit_of_measurement"] == "°C" and attrs["mode"] == "shadow"
    assert slab_val == pytest.approx(25.8 + P.s0, abs=0.01)
    stored = ctx.state_manager.operational[tns.STATE_KEY]
    assert stored["x"] is not None and stored["pending"]
    assert os.path.exists(tmp_path / "two_node_log.jsonl")


@pytest.mark.parametrize("mode_cfg, climate", [("off", "heating"), ("shadow", "cooling")])
def test_route_steps_are_noops_when_disabled(tmp_path, monkeypatch, mode_cfg, climate):
    from src import cycle_routes

    tns._RUNTIMES.clear()
    monkeypatch.setattr(config, "TWO_NODE_MODE", mode_cfg)
    ctx = _ctx(tmp_path, climate)
    cycle_routes.step_two_node_observe(ctx)
    cycle_routes.step_two_node_shadow(ctx)
    assert ctx.ha_client.published == {}
    assert tns.STATE_KEY not in ctx.state_manager.operational


def test_route_step_never_raises(tmp_path):
    from src import cycle_routes

    ctx = _ctx(tmp_path)
    ctx.ha_client = None   # broken client
    cycle_routes.step_two_node_observe(ctx)
    cycle_routes.step_two_node_shadow(ctx)


def test_blocking_route_runs_observer(tmp_path, monkeypatch):
    from src import cycle_routes

    called = []
    monkeypatch.setattr(cycle_routes, "step_two_node_observe", lambda ctx: called.append("obs"))
    monkeypatch.setattr(cycle_routes, "step_record_building_sample", lambda ctx: None)
    monkeypatch.setattr(cycle_routes, "save_state", lambda **kw: None)
    ctx = _ctx(tmp_path)
    ctx.blocking_entities = []
    ctx.state = {}
    ctx.blocking_reasons = []
    cycle_routes.run_blocking_route(ctx)
    assert called == ["obs"]


def test_cascade_without_integral_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TWO_NODE_CASCADE_TI_HOURS", 0.0)
    rt, ss = _steady_runtime(tmp_path)
    m = meas(22.0, ss["power_kw"], ss["outlet"], ss["slab"] - P.s0)
    c1 = rt.plan(600.0, m, P, _steady_features(), ss["outlet"], 22.3)["C"]
    c2 = rt.plan(7200.0, m, P, _steady_features(), ss["outlet"], 22.3)["C"]
    assert c1["integral_kh"] == 0.0 and c2["outlet"] == pytest.approx(c1["outlet"])
    assert c1["slab_target"] == pytest.approx(ss["slab"] + 2.0 * 0.3, abs=1e-3)  # logged rounded


def test_cascade_feedforward_ignores_distant_sun(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TWO_NODE_CASCADE_TI_HOURS", 0.0)
    rt, ss = _steady_runtime(tmp_path)
    m = meas(22.3, ss["power_kw"], ss["outlet"], ss["slab"] - P.s0)
    f = _steady_features()
    for h in range(8, 13):
        f[f"pv_forecast_electrical_{h}h"] = 4000.0   # sunny noon in 8-12 h
    c = rt.plan(600.0, m, P, f, ss["outlet"], 22.3)["C"]
    assert c["slab_steady"] == pytest.approx(ss["slab"], abs=0.01)


def test_numpy_inputs_are_logged_and_persisted(tmp_path):
    """Values from numpy / pandas must not drop log rows silently."""
    rt, ss = _steady_runtime(tmp_path)
    m = tns.Measurement(room=np.float64(22.0), outdoor=np.float64(0.0), outlet=np.float64(ss["outlet"]),
                        inlet=np.float64(ss["slab"] - P.s0), power_kw=np.float64(ss["power_kw"]),
                        flow_lpm=13.2, pv_kw=np.float64(0.0), sun=np.float64(0.0),
                        fireplace=np.float64(0.0), dhw=np.bool_(False))
    rt.observe(600.0, m, P)
    rt.plan(600.0, m, P, _steady_features(), np.float64(ss["outlet"]), np.float64(22.3))
    rt.persist()
    rows = [json.loads(line) for line in open(tmp_path / "log.jsonl")]
    assert [r["type"] for r in rows] == ["cycle"]
    assert isinstance(rows[0]["C"]["frozen"], bool)
    assert rt.state_manager.operational[tns.STATE_KEY]["x"]


def test_disturbance_decays_in_forecasts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TWO_NODE_DISTURBANCE_DECAY_HOURS", 3.0)
    rt, ss = _steady_runtime(tmp_path)
    rt.state["x"][2] = 1.0                      # e.g. 10 guests
    m = meas(22.3, ss["power_kw"], ss["outlet"], ss["slab"] - P.s0)
    row = rt.plan(600.0, m, P, _steady_features(), ss["outlet"], 22.3)
    p8 = row["A"]["pred"]["8"]
    assert p8["p3b_nodist"] < p8["p3b"] < p8["p3b_constdist"]
    assert row["state"]["dist_decay_h"] == 3.0
    np.testing.assert_allclose(tns.disturbance_profile(3), np.exp(-(np.arange(3) + 0.5) / 6 / 3.0))


def test_zero_decay_keeps_disturbance_constant(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TWO_NODE_DISTURBANCE_DECAY_HOURS", 0.0)
    rt, ss = _steady_runtime(tmp_path)
    rt.state["x"][2] = 1.0
    m = meas(22.3, ss["power_kw"], ss["outlet"], ss["slab"] - P.s0)
    p8 = rt.plan(600.0, m, P, _steady_features(), ss["outlet"], 22.3)["A"]["pred"]["8"]
    assert p8["p3b"] == p8["p3b_constdist"]


def test_decayed_disturbance_keeps_cascade_heating(tmp_path, monkeypatch):
    """Guests now must not switch the cascade off for the whole night."""
    rt, ss = _steady_runtime(tmp_path)
    rt.state["x"][2] = 1.0
    m = meas(22.3, ss["power_kw"], ss["outlet"], ss["slab"] - P.s0)
    monkeypatch.setattr(config, "TWO_NODE_DISTURBANCE_DECAY_HOURS", 0.0)
    c_const = rt.plan(600.0, m, P, _steady_features(), ss["outlet"], 22.3)["C"]
    monkeypatch.setattr(config, "TWO_NODE_DISTURBANCE_DECAY_HOURS", 3.0)
    c_decay = rt.plan(1200.0, m, P, _steady_features(), ss["outlet"], 22.3)["C"]
    assert c_decay["slab_steady"] > c_const["slab_steady"]
    assert c_decay["outlet"] > c_const["outlet"]


# --- parallel "auto" parameter set, interval power, fit sensor ---------------
class HistoryHA(FakeHA):
    """FakeHA that also answers history requests (thermal power with a defrost)."""

    def __init__(self, states, start):
        super().__init__(states)
        self.start = start
        self.history_calls = 0

    def get_history_bulk(self, ids, start, end, timeout=120):
        from datetime import datetime, timezone
        self.history_calls += 1
        t = lambda s: datetime.fromtimestamp(self.start + s, tz=timezone.utc).isoformat()  # noqa: E731
        out = []
        if "sensor.pth" in ids:
            out.append([{"entity_id": "sensor.pth", "state": "3000", "last_changed": t(0)},
                        {"state": "-7000", "last_changed": t(120)},
                        {"state": "3000", "last_changed": t(540)}])
        if "binary_sensor.dhw" in ids:
            out.append([{"entity_id": "binary_sensor.dhw", "state": "off", "last_changed": t(0)}])
        return out


def test_interval_mean_power_includes_short_defrost():
    ha = HistoryHA({}, 2_000_000.0)
    mean = tns.interval_mean_power(ha, 2_000_000.0, 2_000_600.0)
    # 2 min at 3 kW, 7 min at -7 kW, 1 min at 3 kW
    assert mean == pytest.approx((3 * 3.0 - 7 * 7.0) / 10.0)
    assert tns.interval_mean_power(ha, 2_000_000.0, 2_000_030.0) is None   # too short
    assert tns.interval_mean_power(FakeHA({}), 0.0, 600.0) is None          # no history API


def test_interval_mean_power_exact_for_unaligned_intervals():
    """Intervals not on whole minutes: no extra minute at the edges."""
    ha = HistoryHA({}, 2_000_007.0)
    start = 2_000_007.0 + 30.0                      # between minute marks
    mean = tns.interval_mean_power(ha, start, start + 600.0)
    # 90 s at 3 kW, 420 s at -7 kW, 90 s at 3 kW
    assert mean == pytest.approx((180 * 3.0 - 420 * 7.0) / 600.0)


def test_hold_mean_dhw_and_unknown_power():
    ev = [(0.0, 2000.0), (300.0, None)]
    assert tns.hold_mean(ev, [], 0.0, 600.0) == pytest.approx(2.0)       # half unknown: still enough
    assert tns.hold_mean([(400.0, 2000.0)], [], 0.0, 600.0) is None       # mostly unknown
    assert tns.hold_mean([(0.0, 2000.0)], [(0.0, 0.0), (300.0, 1.0)], 0.0, 600.0) == pytest.approx(1.0)


def test_observer_uses_interval_power(tmp_path):
    rt, ss = _steady_runtime(tmp_path)
    m = meas(22.3, 3.0, ss["outlet"], ss["slab"] - P.s0)
    info = rt.observe(600.0, m, P, interval_power_kw=-4.0)
    assert info["power_source"] == "interval_mean" and info["power_kw"] == -4.0
    rt2, _ = _steady_runtime(tmp_path / "b")
    info2 = rt2.observe(600.0, m, P)
    assert info2["power_source"] == "held_reading"
    assert rt.state["x"][1] < rt2.state["x"][1]          # defrost cooled the screed


def _write_auto(tmp_path, monkeypatch, **changes):
    import json as _json
    from dataclasses import replace as _replace
    from src import two_node_fit
    monkeypatch.setattr(config, "TWO_NODE_DATA_DIR", str(tmp_path / "data"))
    os.makedirs(two_node_fit.data_dir(), exist_ok=True)
    auto = _replace(P, **changes)
    with open(os.path.join(two_node_fit.data_dir(), two_node_fit.PARAMS_FILE), "w") as fh:
        _json.dump({"params": {k: getattr(auto, k) for k in ("cr", "cs", "r", "u", "gpv", "bl", "gfp", "q0", "s0", "eta")},
                    "val_mae_4h": 0.09, "accepted_at": "2026-12-01T03:20:00+00:00"}, fh)
    with open(os.path.join(two_node_fit.data_dir(), two_node_fit.STATUS_FILE), "w") as fh:
        _json.dump({"finished_at": "2026-12-01T03:21:00+00:00", "store_rows": 8000,
                    "fit": {"status": "accepted", "reasons": []}}, fh)
    tns._AUTO_CACHE.update(mtime=None, params=None)


def test_auto_variant_runs_in_parallel_and_config_is_published(tmp_path, monkeypatch):
    from src import cycle_routes
    tns._RUNTIMES.clear()
    _write_auto(tmp_path, monkeypatch, gfp=5.0, cr=28.0)
    monkeypatch.setattr(config, "TWO_NODE_PARAMS_SOURCE", "config")
    ctx = _ctx(tmp_path)
    cycle_routes.step_two_node_observe(ctx)
    cycle_routes.step_two_node_shadow(ctx)
    op = ctx.state_manager.operational
    assert op["two_node"]["x"] and op["two_node_auto"]["x"]
    assert os.path.exists(tmp_path / "two_node_log.jsonl")
    assert os.path.exists(tmp_path / "two_node_auto_log.jsonl")
    pub = ctx.ha_client.published
    assert pub["sensor.ml_heating_two_node_slab_temp"][1]["variant"] == "config"
    assert "auto_screed" in pub["sensor.ml_heating_two_node_slab_temp"][1]
    assert "auto_c_outlet" in pub["sensor.ml_heating_two_node_outlet_cascade"][1]
    assert pub["sensor.ml_heating_two_node_fit"][0] == 0.09


def test_params_source_auto_publishes_auto(tmp_path, monkeypatch):
    from src import cycle_routes
    tns._RUNTIMES.clear()
    _write_auto(tmp_path, monkeypatch, gfp=5.0)
    monkeypatch.setattr(config, "TWO_NODE_PARAMS_SOURCE", "auto")
    ctx = _ctx(tmp_path)
    cycle_routes.step_two_node_observe(ctx)
    cycle_routes.step_two_node_shadow(ctx)
    pub = ctx.ha_client.published
    assert pub["sensor.ml_heating_two_node_slab_temp"][1]["variant"] == "auto"
    assert "config_screed" in pub["sensor.ml_heating_two_node_slab_temp"][1]


def test_without_auto_params_only_config_runs(tmp_path, monkeypatch):
    from src import cycle_routes
    tns._RUNTIMES.clear()
    monkeypatch.setattr(config, "TWO_NODE_DATA_DIR", str(tmp_path / "empty"))
    tns._AUTO_CACHE.update(mtime=None, params=None)
    monkeypatch.setattr(config, "TWO_NODE_PARAMS_SOURCE", "auto")   # falls back to config
    ctx = _ctx(tmp_path)
    cycle_routes.step_two_node_observe(ctx)
    assert "two_node_auto" not in ctx.state_manager.operational
    assert ctx.ha_client.published["sensor.ml_heating_two_node_slab_temp"][1]["variant"] == "config"


def test_observe_step_starts_scheduler(tmp_path, monkeypatch):
    from src import cycle_routes, two_node_fit
    calls = []
    monkeypatch.setattr(two_node_fit, "maybe_start", lambda: calls.append(1))
    tns._RUNTIMES.clear()
    cycle_routes.step_two_node_observe(_ctx(tmp_path))
    assert calls == [1]
