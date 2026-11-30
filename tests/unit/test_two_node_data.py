"""Tests for the shared two-node data layer (HA events -> grid, fit options)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src import two_node_data as tdd
from src import two_node_model as tn

T0 = pd.Timestamp("2026-12-01 00:00", tz="UTC")


def at(minutes):
    return T0 + pd.Timedelta(minutes=minutes)


def test_events_are_held_and_unavailable_is_nan():
    ev = [(at(0), 20.0), (at(3), None), (at(5), 22.0)]
    m = tdd.events_to_minutes(ev, at(0), at(8))
    assert list(m.values[:3]) == [20.0, 20.0, 20.0]
    assert np.isnan(m.values[3]) and np.isnan(m.values[4])
    assert list(m.values[5:]) == [22.0, 22.0, 22.0]


def test_grid_mean_counts_partial_minutes_and_share():
    ev = [(at(-1), 10.0), (at(5), 20.0)]
    m = tdd.events_to_minutes(ev, at(0), at(10))
    mean, share = tdd.minutes_to_grid(m, pd.DatetimeIndex([at(10)]))
    assert mean.iloc[0] == pytest.approx(15.0)      # 5 min at 10, 5 min at 20
    assert share.iloc[0] == 1.0


def _base_events(power_w):
    flat = lambda v: [(at(-60), v)]  # noqa: E731
    return {"room": flat(22.0), "outdoor": flat(0.0), "outlet": flat(29.0), "inlet": flat(26.0),
            "power_w": power_w, "pv_w": flat(0.0), "dhw": [(at(-60), 0.0), (at(20), 1.0), (at(30), 0.0)],
            "fireplace": flat(0.0), "sun": flat(0.0)}


def test_grid_from_events_applies_dhw_and_defrost_rules():
    power = [(at(-60), 3000.0), (at(20), 6000.0), (at(40), -7000.0), (at(47), 3000.0)]
    g = tdd.grid_from_events(_base_events(power), at(0), at(60))
    assert list(g.index) == [at(10 * k) for k in range(1, 7)]
    assert g.P.loc[at(10)] == pytest.approx(3.0)
    assert g.P.loc[at(30)] == pytest.approx(0.0)              # DHW: no heat into the screed
    assert g.P.loc[at(50)] == pytest.approx((7 * -7.0 + 3 * 3.0) / 10)   # defrost negative
    assert g.dhw.loc[at(30)] == 1.0 and g.heating.loc[at(30)] == 0.0
    assert g.heating.loc[at(10)] == 1.0 and g.ok.all()


def test_missing_room_data_marks_interval_not_ok():
    ev = _base_events([(at(-60), 3000.0)])
    ev["room"] = [(at(-60), 22.0), (at(10), None), (at(18), 22.0)]
    g = tdd.grid_from_events(ev, at(0), at(30))
    assert g.ok.loc[at(10)] and not g.ok.loc[at(20)] and g.ok.loc[at(30)]


def test_window_starts_require_contiguous_grid():
    idx = pd.date_range(T0, periods=400, freq="10min")
    g = pd.DataFrame({c: 1.0 for c in tdd.GRID_COLUMNS}, index=idx)
    g["fireplace"] = 0.0
    g["ok"] = True
    full = tdd.window_starts(g, idx[0], idx[-1])
    holed = tdd.window_starts(g.drop(idx[200:203]), idx[0], idx[-1])
    assert len(full) > len(holed) > 0


def _synthetic_windows(truth, n_days=4, seed=1):
    rng = np.random.default_rng(seed)
    n = n_days * 144
    idx = pd.date_range(T0, periods=n, freq="10min")
    hour = idx.hour + idx.minute / 60
    ta = 3 + 4 * np.sin(2 * np.pi * (hour - 9) / 24)
    outlet = 28 + 1.5 * np.sin(np.arange(n) / 15) + rng.normal(0, 0.3, n)
    heating = (rng.uniform(size=n) > 0.15).astype(float)
    tr, ts = np.empty(n), np.empty(n)
    r_, s_ = 22.3, 25.5
    p_hist = np.empty(n)
    for k in range(n):
        p_hist[k] = float(tn.planned_power(truth, outlet[k], s_, heating[k]))
        r_, s_ = tn.step(truth, r_, s_, ta[k], truth.q0, p_hist[k])
        tr[k], ts[k] = r_, s_
    g = pd.DataFrame({"RT": tr, "AT": ta, "VLT": outlet, "RLT": ts - truth.s0, "P": p_hist, "PV": 0.0,
                      "sun": 0.0, "fireplace": 0.0, "dhw": 0.0, "heating": heating, "ok": True}, index=idx)
    return tdd.Windows(g, tdd.window_starts(g, idx[0], idx[-1]))


def test_fixed_parameter_is_kept_and_fit_is_close():
    truth = replace(tn.TwoNodeParams(), gfp=0.0)
    w = _synthetic_windows(truth)
    start = replace(truth, cr=truth.cr * 1.3, q0=0.4)
    p = tdd.fit(w, start, fixed={"u"})
    assert p.u == start.u
    err = np.abs(w.obs - tdd.predict(p, w)).mean()
    assert err < 0.02


def test_prior_pulls_towards_previous_parameters():
    truth = replace(tn.TwoNodeParams(), gfp=0.0)
    w = _synthetic_windows(truth, n_days=3)
    prior = replace(truth, cr=truth.cr * 1.4)
    free = tdd.fit(w, prior, x0=prior)
    held = tdd.fit(w, prior, prior=prior, prior_weight=1.0, x0=prior)
    assert abs(held.cr - prior.cr) < abs(free.cr - prior.cr)


def test_helpers():
    p = tn.TwoNodeParams()
    assert tdd.at_bounds(replace(p, eta=1.0), ["eta", "cr"]) == ["eta"]
    taus = tdd.eigen_time_constants(p)
    assert taus[0] < 5 < 20 < taus[1]
    curve = tdd.heating_curve(p)
    assert curve[-10] > curve[0] > curve[10]


def test_grid_index_contains_only_complete_intervals():
    assert list(tdd.grid_index(at(0), at(30))) == [at(10), at(20), at(30)]
    assert list(tdd.grid_index(at(3), at(30))) == [at(20), at(30)]
    assert list(tdd.grid_index(at(3), at(29))) == [at(20)]
