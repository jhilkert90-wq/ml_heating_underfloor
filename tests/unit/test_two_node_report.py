"""Tests for the readable two-node report used by the dashboard tab."""

import json
from datetime import datetime, timezone

import pandas as pd

from src import two_node_report as rep


def _write_log(path, n=120, e_p3b=0.08, e_legacy=0.4):
    t0 = pd.Timestamp("2026-12-01 00:00", tz="UTC")
    with open(path, "w", encoding="utf-8") as fh:
        for i in range(n):
            ts = (t0 + pd.Timedelta(minutes=10 * i)).isoformat()
            fh.write(json.dumps({"type": "cycle", "ts": ts, "target": 22.3,
                                 "meas": {"room": 22.1, "fireplace": False},
                                 "A": {"outlet": 30.0}, "B": {"outlet": 31.0},
                                 "C": {"outlet": 29.5, "hp_off": False},
                                 "state": {"screed": 24.0, "dist_kw": 0.05}}) + "\n")
            for lead in rep.LEADS:
                sign = 1 if i % 2 else -1
                fh.write(json.dumps({"type": "resolved", "ts": ts, "lead_h": lead, "actual": 22.1,
                                     "e_p3b": sign * e_p3b, "e_legacy": e_legacy}) + "\n")
        fh.write("kaputte zeile\n")


def test_load_and_summarize_log(tmp_path):
    path = str(tmp_path / "two_node_log.jsonl")
    _write_log(path)
    res, cyc = rep.load_log(path)
    assert len(cyc) == 120 and len(res) == 480
    s = rep.summarize(res, cyc)
    l4 = s["leads"][4.0]
    assert abs(l4["p3b"]["mae"] - 0.08) < 1e-9
    assert abs(l4["p3b"]["bias"]) < 1e-9
    assert abs(l4["legacy"]["bias"] - 0.4) < 1e-9
    assert abs(s["B"]["mean"] - 1.0) < 1e-9 and s["B"]["higher"] == 1.0
    assert abs(s["C"]["mean"] + 0.5) < 1e-9 and s["C"]["lower"] == 1.0
    assert abs(s["room"]["mean"] + 0.2) < 1e-6
    assert s["C_hp_off_share"] == 0.0


def test_since_filter_and_rotated_part(tmp_path):
    path = str(tmp_path / "log.jsonl")
    _write_log(path + ".1", n=10)
    _write_log(path, n=10)
    res, cyc = rep.load_log(path)
    assert len(cyc) == 20
    res, cyc = rep.load_log(path, since=pd.Timestamp("2026-12-01 01:00", tz="UTC"))
    assert len(cyc) == 8


def test_explain_and_readiness(tmp_path):
    path = str(tmp_path / "log.jsonl")
    _write_log(path)
    s = rep.summarize(*rep.load_log(path))
    lines = rep.explain(s, "auto")
    assert any("✅" in line for line in lines)
    assert all(isinstance(line, str) and line for line in lines)
    assert not rep.accuracy_table(s).empty

    _write_log(path, e_p3b=0.3)
    s = rep.summarize(*rep.load_log(path))
    assert "⏳" in rep.readiness(s)[0]

    assert "mindestens 100" in rep.readiness(rep.summarize(pd.DataFrame(), pd.DataFrame()))[0]


def test_readiness_without_legacy_values():
    s = {"leads": {4.0: {"n": 200, "p3b": {"mae": 0.05, "bias": 0.0, "n": 200}}}}
    text = rep.readiness(s)[0]
    assert "⏳" in text and "aktuellen Modells" in text


def test_empty_log_explains_something():
    s = rep.summarize(pd.DataFrame(), pd.DataFrame())
    assert rep.explain(s, "config")


def test_reason_texts_are_german_sentences():
    codes = [{"code": "no_data"},
             {"code": "few_windows", "train": 3, "min_train": 50, "val": 1, "min_val": 50},
             {"code": "bounds", "params": ["gfp"]},
             {"code": "worse", "new": 0.12, "old": 0.1},
             {"code": "curve", "change": 1.4},
             {"code": "tau"}, {"code": "invalid"}, {"code": "error", "message": "boom"}]
    texts = [rep.reason_text(c) for c in codes]
    assert all(t.endswith(".") or "boom" in t for t in texts)
    assert "Kaminwärme" in texts[2]
    assert "0,120" in texts[3]
    assert rep.fit_reasons({"reasons": ["alt"]}) == ["alt"]


def test_fit_headline_levels():
    assert rep.fit_headline(None)[0] == "info"
    ok = {"finished_at": "2026-12-01T02:30:00+00:00",
          "fit": {"status": "accepted", "val_mae_new": {"4h": 0.1}, "val_mae_current": {"4h": 0.12}}}
    level, text = rep.fit_headline(ok)
    assert level == "success" and "0,100" in text and "01.12.2026 03:30" in text
    bad = {"finished_at": "2026-12-01T02:30:00+00:00",
           "fit": {"status": "rejected", "reason_codes": [{"code": "tau"}]}}
    assert rep.fit_headline(bad)[0] == "warning"
    err = {"fit": {"status": "error", "reason_codes": [{"code": "error", "message": "x"}]}}
    assert rep.fit_headline(err)[0] == "error"


def test_param_table_and_changes():
    old = {"cr": 24.0, "gfp": 1.0, "eta": 1.0}
    new = {"cr": 24.1, "gfp": 1.5, "eta": 1.0}
    table = rep.param_table({"a": old, "b": new, "c": None})
    assert len(table) == len(rep.PARAM_INFO) and table["c"].isna().all()
    changes = rep.describe_changes(old, new)
    assert len(changes) == 1 and "Kaminwärme steigt" in changes[0] and "+50 %" in changes[0]
    assert rep.describe_changes(None, new) == []


def test_derived_values_are_plausible():
    d = rep.derived({})
    assert d["curve"][-15] > d["curve"][20]
    assert d["step_02_h"] is not None and d["step_02_h"] > 2
    assert d["taus"][0] < d["taus"][1]


def test_history_table(tmp_path):
    path = tmp_path / "fit_history.jsonl"
    rows = [{"finished_at": "2026-12-01T02:30:00+00:00", "store_from": "2026-10-01T00:00:00+00:00",
             "store_to": "2026-12-01T00:00:00+00:00",
             "fit": {"status": "accepted", "val_mae_new": {"4h": 0.10123}, "val_mae_current": {"4h": 0.11},
                     "clipped": {"gfp": 2.0}}},
            {"finished_at": "2026-12-02T02:30:00+00:00",
             "fit": {"status": "rejected", "reason_codes": [{"code": "tau"}]}}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\nmüll\n", encoding="utf-8")
    t = rep.history_table(str(path))
    assert len(t) == 2
    assert t.iloc[0]["Ergebnis"].startswith("⚠️")
    assert t.iloc[1]["Abweichung 4 h neu (K)"] == 0.101
    assert t.iloc[1]["Daten (Tage)"] == 61.0
    assert t.iloc[1]["begrenzt"] == "Kaminwärme"
    assert rep.history_table(str(tmp_path / "fehlt.jsonl")).empty


def test_next_run():
    tz = timezone.utc
    now = datetime(2026, 12, 1, 1, 0, tzinfo=tz)
    assert rep.next_run("03:15", None, now) == datetime(2026, 12, 1, 3, 15, tzinfo=tz)
    assert rep.next_run("03:15", {"date": "2026-12-01"}, now).day == 2
    later = datetime(2026, 12, 1, 4, 0, tzinfo=tz)
    assert rep.next_run("03:15", None, later).day == 2
    assert rep.next_run("kaputt", None, now).hour == 3
