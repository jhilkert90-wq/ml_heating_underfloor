"""Tests for the two-node (room + screed) model core."""

import numpy as np
import pytest

from src import two_node_model as tn

P = tn.TwoNodeParams()


def test_steady_state_holds_target():
    ss = tn.steady_state(P, 22.3, 0.0, P.q0)
    n = int(400 / tn.STEP_H)
    tr, ts = tn.simulate(P, 22.3, ss["slab"], np.zeros(n), P.q0, outlet=ss["outlet"])
    assert tr[-1] == pytest.approx(22.3, abs=1e-6)
    assert ts[-1] == pytest.approx(ss["slab"], abs=1e-6)
    assert ss["power_kw"] == pytest.approx(P.u * 22.3 - P.q0)


def test_heating_curve_matches_identification():
    # Values reported in plans/p3b_two_node_model.md (RT 22.3 °C, 13.2 l/min)
    curve = {ta: tn.steady_state(P, 22.3, ta, P.q0)["outlet"] for ta in (-10, 0, 10)}
    assert curve[-10] == pytest.approx(31.4, abs=0.1)
    assert curve[0] == pytest.approx(28.4, abs=0.1)
    assert curve[10] == pytest.approx(25.4, abs=0.1)


def test_step_response_is_slow():
    d = tn.step_response(P, 2.0, hours=24)
    t_02 = (np.argmax(d >= 0.2) + 1) * tn.STEP_H
    assert d[5] < 0.02            # 1 h: practically nothing
    assert 7.0 < t_02 < 10.0      # +0.2 K only after ~8.5 h
    assert np.all(np.diff(d) >= -1e-12)


def test_vectorised_matches_scalar():
    rng = np.random.default_rng(1)
    ta = rng.uniform(-5, 5, (3, 30))
    gain = rng.uniform(0, 1, (3, 30))
    power = rng.uniform(-1, 6, (3, 30))
    tr0 = np.array([21.5, 22.0, 22.4]); ts0 = np.array([24.0, 25.5, 26.0])
    vec, _ = tn.simulate(P, tr0, ts0, ta, gain, power=power)
    for i in range(3):
        one, _ = tn.simulate(P, tr0[i], ts0[i], ta[i], gain[i], power=power[i])
        assert np.allclose(vec[i], one)


def test_planned_power_gates_and_caps():
    assert tn.planned_power(P, 28.0, 30.0) == 0.0                  # outlet below screed
    assert tn.planned_power(P, 30.0, 28.0) == pytest.approx(2 * P.kw)
    assert tn.planned_power(P, 60.0, 20.0) == pytest.approx(P.p_max)
    assert tn.planned_power(P, 30.0, 28.0, heating=0.0) == 0.0     # DHW / HP off


def test_gains_terms():
    assert tn.gains_kw(P) == pytest.approx(P.q0)
    assert tn.gains_kw(P, pv_kw=1.0) == pytest.approx(P.q0 + P.gpv)
    assert tn.gains_kw(P, pv_kw=1.0, sun_protection=1.0) == pytest.approx(
        P.q0 + P.gpv * (1 - P.bl))
    assert tn.gains_kw(P, fireplace=1.0, disturbance_kw=0.1) == pytest.approx(
        P.q0 + P.gfp + 0.1)


def test_flow_override_and_validation():
    assert P.kw == pytest.approx(13.2 * 4.186 / 60)
    assert P.with_flow(20.0).flow_lpm == 20.0
    assert P.with_flow(None) is P and P.with_flow(0.0) is P
    assert P.with_flow(float("nan")) is P
    assert P.valid()
    assert not tn.TwoNodeParams(cr=0.0).valid()


def test_hourly_to_steps_interpolates_and_holds():
    v = tn.hourly_to_steps([0.0, 6.0], 12)
    assert v[0] == pytest.approx(0.5)      # mid of first 10 min
    assert v[5] == pytest.approx(5.5)
    assert v[-1] == pytest.approx(6.0)     # held beyond the last hour
    assert np.all(tn.hourly_to_steps([3.0], 4) == 3.0)
    assert np.all(tn.hourly_to_steps([], 4) == 0.0)
