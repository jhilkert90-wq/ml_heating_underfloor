"""Tests for the nightly two-node fit (store, HA ingest, checks, scheduler)."""

import json
import os
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from src import config
from src import two_node_data as tdd
from src import two_node_fit as tf
from src import two_node_model as tn

T0 = pd.Timestamp("2026-12-01 00:00", tz="UTC")
TRUTH = replace(tn.TwoNodeParams(), gfp=0.0)


@pytest.fixture(autouse=True)
def _cfg(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TWO_NODE_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(config, "TWO_NODE_MODE", "shadow")
    monkeypatch.setattr(config, "TWO_NODE_FIT_ENABLED", True)
    monkeypatch.setattr(config, "TWO_NODE_FIT_TIME", "03:15")
    monkeypatch.setattr(config, "TWO_NODE_FIT_WINDOW_DAYS", 60)
    monkeypatch.setattr(config, "TWO_NODE_FIT_VALIDATION_DAYS", 2)
    monkeypatch.setattr(config, "TWO_NODE_FIT_MAX_STEP", 0.15)
    for key, eid in (("INDOOR_TEMP", "sensor.rt"), ("OUTDOOR_TEMP", "sensor.at"),
                     ("ACTUAL_OUTLET_TEMP", "sensor.vl"), ("INLET_TEMP", "sensor.rl"),
                     ("THERMAL_POWER", "sensor.pth"), ("PV_POWER", "sensor.pv"),
                     ("DHW_STATUS", "binary_sensor.ww"), ("FIREPLACE_STATUS", "binary_sensor.fp"),
                     ("SUN_PROTECTION", "")):
        monkeypatch.setattr(config, f"{key}_ENTITY_ID", eid)
    for k in tdd.PARAM_KEYS:
        monkeypatch.setattr(config, f"TWO_NODE_{k.upper()}", getattr(TRUTH, k))
    monkeypatch.setattr(config, "TWO_NODE_FLOW_LPM", 13.2)
    monkeypatch.setattr(tf, "_now", lambda: (T0 + pd.Timedelta(days=12)).to_pydatetime())


def synthetic_grid(days=12, seed=0, params=TRUTH):
    rng = np.random.default_rng(seed)
    n = days * 144
    idx = pd.date_range(T0 + pd.Timedelta("10min"), periods=n, freq="10min")
    hour = idx.hour + idx.minute / 60
    ta = 2 + 5 * np.sin(2 * np.pi * (hour - 9) / 24) + np.linspace(-4, 4, n)
    outlet = 28 + 1.5 * np.sin(np.arange(n) / 15) + rng.normal(0, 0.3, n)
    heating = (rng.uniform(size=n) > 0.15).astype(float)
    tr, ts, pw = np.empty(n), np.empty(n), np.empty(n)
    r_, s_ = 22.3, 25.5
    for k in range(n):
        pw[k] = float(tn.planned_power(params, outlet[k], s_, heating[k]))
        r_, s_ = tn.step(params, r_, s_, ta[k], params.q0, pw[k])
        tr[k], ts[k] = r_, s_
    return pd.DataFrame({"RT": tr, "AT": ta, "VLT": outlet, "RLT": ts - params.s0, "P": pw, "PV": 0.0,
                         "sun": 0.0, "fireplace": 0.0, "dhw": 0.0, "heating": heating, "ok": True}, index=idx)


def test_store_roundtrip_and_upsert(tmp_path):
    g = synthetic_grid(days=2)
    tf.save_store(g)
    back = tf.load_store()
    assert len(back) == len(g) and back.ok.dtype == bool
    np.testing.assert_allclose(back.RT.to_numpy(), g.RT.to_numpy())
    newer = g.iloc[-10:].copy(); newer["RT"] = 99.0
    merged = tf.upsert(back, newer, prefer_new=True)
    assert len(merged) == len(g) and (merged.RT.iloc[-10:] == 99.0).all()
    kept = tf.upsert(back, newer, prefer_new=False)
    assert (kept.RT.iloc[-10:] != 99.0).all()
    meta = json.load(open(os.path.join(tf.data_dir(), tf.META_FILE)))
    assert meta["version"] == tdd.DATA_RULES_VERSION and meta["rows"] == len(g)


def test_seed_import_does_not_override_store():
    store = synthetic_grid(days=2).iloc[100:]
    seed = synthetic_grid(days=2).copy(); seed["RT"] = 10.0
    os.makedirs(os.path.join(tf.data_dir(), "seed"))
    seed.index.name = "ts"
    seed[tdd.GRID_COLUMNS].to_csv(os.path.join(tf.data_dir(), "seed", "s.csv.gz"), compression="gzip")
    merged, done = tf.import_seeds(store)
    assert done == ["s.csv.gz"]
    assert (merged.RT.iloc[:100] == 10.0).all() and (merged.RT.iloc[100:] != 10.0).all()
    assert os.path.exists(os.path.join(tf.data_dir(), "seed", "imported", "s.csv.gz"))


class FakeHA:
    def __init__(self, series):
        self.series = series
        self.calls = []

    def get_history_bulk(self, ids, start, end, timeout=120):
        self.calls.append((start, end))
        out = []
        for eid in ids:
            ser = self.series.get(eid)
            if ser is None:
                continue
            before = ser[ser.index <= pd.Timestamp(start)]
            inside = ser[(ser.index > pd.Timestamp(start)) & (ser.index <= pd.Timestamp(end))]
            recs = [{"entity_id": eid, "state": str(before.iloc[-1]), "last_changed": pd.Timestamp(start).isoformat()}] \
                if len(before) else []
            recs += [{"state": str(v), "last_changed": t.isoformat()} for t, v in inside.items()]
            if recs:
                recs[0]["entity_id"] = eid
                out.append(recs)
        return out


def test_ingest_builds_grid_from_history():
    g = synthetic_grid(days=3)
    series = {"sensor.rt": g.RT, "sensor.at": g.AT, "sensor.vl": g.VLT, "sensor.rl": g.RLT,
              "sensor.pth": g.P * 1000, "sensor.pv": g.PV,
              "binary_sensor.ww": pd.Series("off", index=g.index),
              "binary_sensor.fp": pd.Series("off", index=g.index)}
    ha = FakeHA(series)
    store = g.iloc[:144]                       # first day already stored
    out, info = tf.ingest(ha, store, now=(T0 + pd.Timedelta(days=3)).to_pydatetime())
    assert info["status"] == "ok" and len(ha.calls) >= 2
    assert out.index.max() >= T0 + pd.Timedelta(days=3) - pd.Timedelta(minutes=20)
    common = out.index.intersection(g.index[150:])
    np.testing.assert_allclose(out.loc[common, "RT"], g.loc[common, "RT"], atol=0.05)


def test_ingest_requires_core_entities(monkeypatch):
    monkeypatch.setattr(config, "THERMAL_POWER_ENTITY_ID", "")
    _, info = tf.ingest(FakeHA({}), synthetic_grid(days=1))
    assert info["status"] == "skipped" and "power_w" in info["reason"]


def test_parse_history_maps_binary_and_unavailable():
    raw = [[{"entity_id": "binary_sensor.ww", "state": "on", "last_changed": "2026-12-01T00:00:00+00:00"},
            {"state": "off", "last_changed": "2026-12-01T00:05:00+00:00"}],
           [{"entity_id": "sensor.rt", "state": "unavailable", "last_changed": "2026-12-01T00:00:00Z"}]]
    ev = tf.parse_history(raw, {"dhw": "binary_sensor.ww", "room": "sensor.rt", "outdoor": "sensor.at"})
    assert [v for _, v in ev["dhw"]] == [1.0, 0.0]
    assert ev["room"][0][1] is None and ev["outdoor"] == []


def test_fit_is_accepted_on_consistent_data_and_written():
    tf.save_store(synthetic_grid(days=12))
    res = tf.fit_once(tf.load_store())
    assert res["status"] == "accepted", res["reasons"]
    saved = json.load(open(os.path.join(tf.data_dir(), tf.PARAMS_FILE)))
    assert set(saved["params"]) == set(tdd.PARAM_KEYS)
    assert tf.load_auto_params() is not None


def test_fit_rejected_with_too_little_data():
    tf.save_store(synthetic_grid(days=2))
    res = tf.fit_once(tf.load_store())
    assert res["status"] == "rejected" and res["reasons"]
    assert not os.path.exists(os.path.join(tf.data_dir(), tf.PARAMS_FILE))


def test_step_limit_clips_large_changes():
    cur = tn.TwoNodeParams()
    new = replace(cur, cr=cur.cr * 2, gfp=cur.gfp + 4.0, q0=cur.q0 + 0.01)
    lim, clipped = tf.limit_step(new, cur, 0.15)
    assert lim.cr == pytest.approx(cur.cr * 1.15)
    assert lim.gfp == pytest.approx(cur.gfp + 0.15 * max(cur.gfp, tdd.PRIOR_SCALE["gfp"]))
    assert lim.q0 == pytest.approx(cur.q0 + 0.01)
    assert set(clipped) == {"cr", "gfp"}


def test_run_writes_status_and_history():
    tf.save_store(synthetic_grid(days=12))
    summary = tf.run(do_ingest=False)
    assert summary["fit"]["status"] in ("accepted", "rejected")
    assert tf.status()["store_rows"] == summary["store_rows"]
    lines = open(os.path.join(tf.data_dir(), tf.HISTORY_FILE)).read().splitlines()
    assert len(lines) == 1


def test_scheduler_due_once_per_day(monkeypatch):
    started = []

    class P:
        def poll(self):
            return 0

    def fake_popen(*a, **k):
        started.append(k["stdout"])
        return P()

    monkeypatch.setattr(tf.subprocess, "Popen", fake_popen)
    tf._PROC = None
    tz = timezone.utc
    assert tf.maybe_start(datetime(2026, 12, 2, 3, 0, tzinfo=tz)) is None       # before 03:15
    assert tf.maybe_start(datetime(2026, 12, 2, 3, 20, tzinfo=tz)) == "started"
    tf._PROC = None
    assert tf.maybe_start(datetime(2026, 12, 2, 9, 0, tzinfo=tz)) is None       # already today
    assert tf.maybe_start(datetime(2026, 12, 3, 3, 16, tzinfo=tz)) == "started"
    assert len(started) == 2
    assert all(log.closed for log in started)      # no file handle left open in the control loop


def test_scheduler_off_when_disabled(monkeypatch):
    monkeypatch.setattr(config, "TWO_NODE_FIT_ENABLED", False)
    tf._PROC = None
    assert tf.maybe_start(datetime(2026, 12, 2, 4, 0, tzinfo=timezone.utc)) is None


def test_first_run_with_empty_store_and_no_ha_data():
    """Very first run: no store, no seed, HA without data -> no crash."""
    summary = tf.run(ha_client=FakeHA({}))
    assert summary["store_rows"] == 0
    assert summary["fit"]["status"] == "rejected"
    assert "not enough data" in summary["fit"]["reasons"][0]
    assert summary["ingest"]["status"] == "ok"
