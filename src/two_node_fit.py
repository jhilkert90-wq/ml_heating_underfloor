"""Nightly identification of the two-node model from Home Assistant history.

Steps (``python -m src.two_node_fit``, started once per night by the add-on):

1. **Ingest** – fetch HA history since the last stored time stamp (normally the
   previous day), build the 10-min grid with :mod:`src.two_node_data` and upsert
   it into a persistent store (``<state dir>/two_node_data/grid.csv.gz``).
   Grid files dropped into ``two_node_data/seed/`` (CSV export of the fit
   script) are merged first; HA data wins where both exist.
2. **Fit** – last ``TWO_NODE_FIT_WINDOW_DAYS`` days, the newest
   ``TWO_NODE_FIT_VALIDATION_DAYS`` held out.  Warm start and a weak prior at
   the current auto parameters, U fixed when the outdoor range is too small.
3. **Checks** – enough data, no bound hit, validation not worse than the
   current set, per-night change limited, heating curve within 1 K, plausible
   time constants.  Accepted parameters go to ``params_auto.json``; every run
   is appended to ``fit_history.jsonl`` and summarised in ``fit_status.json``.

Nothing here changes control.  The auto parameter set runs in parallel to the
configured one in the two-node shadow (see :mod:`src.two_node_shadow`).
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config
from . import two_node_data as tdd
from . import two_node_model as tn

LOGGER = logging.getLogger(__name__)

STORE_FILE = "grid.csv.gz"
META_FILE = "store_meta.json"
PARAMS_FILE = "params_auto.json"
HISTORY_FILE = "fit_history.jsonl"
STATUS_FILE = "fit_status.json"
LAST_RUN_FILE = "fit_last_run.json"
FLAG_FILE = "/data/config/two_node_fit_flag"
PRIOR_WEIGHT = 0.05
MIN_TRAIN_WINDOWS = 200
MIN_VAL_WINDOWS = 50
MIN_AT_RANGE_K = 5.0
MAX_CURVE_CHANGE_K = 1.0
VAL_TOLERANCE = 1.02
RUN_TIMEOUT_S = 1800


# ---------------------------------------------------------------------------
# Paths / small JSON helpers
# ---------------------------------------------------------------------------
def data_dir() -> str:
    explicit = str(getattr(config, "TWO_NODE_DATA_DIR", "") or "")
    if explicit:
        return explicit
    state_file = str(getattr(config, "UNIFIED_STATE_FILE", "") or "unified_thermal_state.json")
    return os.path.join(os.path.dirname(state_file) or ".", "two_node_data")


def _path(name: str) -> str:
    return os.path.join(data_dir(), name)


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_json(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def _now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------
def empty_store() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC", name="ts")
    df = pd.DataFrame({c: pd.Series(dtype=float) for c in tdd.GRID_COLUMNS}, index=idx)
    df["ok"] = df["ok"].astype(bool)
    return df


def load_store() -> pd.DataFrame:
    path = _path(STORE_FILE)
    if not os.path.exists(path):
        return empty_store()
    df = pd.read_csv(path, index_col="ts")
    df.index = pd.to_datetime(df.index, utc=True, format="ISO8601")
    df["ok"] = df["ok"].astype(str).str.lower().isin(["true", "1", "1.0"])
    return df.sort_index()


def save_store(df: pd.DataFrame) -> None:
    os.makedirs(data_dir(), exist_ok=True)
    keep_days = int(config.TWO_NODE_FIT_WINDOW_DAYS) + 7
    cutoff = pd.Timestamp(_now()) - pd.Timedelta(days=keep_days)
    df = df[df.index >= cutoff].sort_index()
    out = df[tdd.GRID_COLUMNS].copy()
    out.index.name = "ts"
    tmp = _path(STORE_FILE + ".tmp")
    out.to_csv(tmp, compression="gzip")
    os.replace(tmp, _path(STORE_FILE))
    _write_json(_path(META_FILE), {
        "version": tdd.DATA_RULES_VERSION,
        "first_ts": out.index.min().isoformat() if len(out) else None,
        "last_ts": out.index.max().isoformat() if len(out) else None,
        "rows": int(len(out)), "updated_at": _now().isoformat(),
    })


def upsert(store: pd.DataFrame, new: pd.DataFrame, prefer_new: bool = True) -> pd.DataFrame:
    if new is None or not len(new):
        return store
    new = new[tdd.GRID_COLUMNS]
    if not len(store):
        return new.sort_index()
    if prefer_new:
        merged = pd.concat([store[~store.index.isin(new.index)], new])
    else:
        merged = pd.concat([store, new[~new.index.isin(store.index)]])
    return merged.sort_index()


def import_seeds(store: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Merge grid files from ``seed/`` (existing store rows win) and archive them."""
    seed_dir = _path("seed")
    files = sorted(glob.glob(os.path.join(seed_dir, "*.csv*")))
    done = []
    for path in files:
        try:
            df = pd.read_csv(path, index_col="ts")
            df.index = pd.to_datetime(df.index, utc=True, format="ISO8601")
            df["ok"] = df["ok"].astype(str).str.lower().isin(["true", "1", "1.0"])
            store = upsert(store, df[tdd.GRID_COLUMNS], prefer_new=False)
            archive = os.path.join(seed_dir, "imported")
            os.makedirs(archive, exist_ok=True)
            shutil.move(path, os.path.join(archive, os.path.basename(path)))
            done.append(os.path.basename(path))
            LOGGER.info("Two-node store: imported seed %s (%d rows)", path, len(df))
        except Exception as exc:
            LOGGER.warning("Two-node store: seed %s not imported: %s", path, exc)
    return store, done


# ---------------------------------------------------------------------------
# Ingest from Home Assistant
# ---------------------------------------------------------------------------
def entity_map() -> Dict[str, str]:
    m = {
        "room": config.INDOOR_TEMP_ENTITY_ID,
        "outdoor": config.OUTDOOR_TEMP_ENTITY_ID,
        "outlet": config.ACTUAL_OUTLET_TEMP_ENTITY_ID,
        "inlet": config.INLET_TEMP_ENTITY_ID,
        "power_w": config.THERMAL_POWER_ENTITY_ID,
        "pv_w": config.PV_POWER_ENTITY_ID,
        "dhw": config.DHW_STATUS_ENTITY_ID,
        "fireplace": config.FIREPLACE_STATUS_ENTITY_ID,
        "sun": config.SUN_PROTECTION_ENTITY_ID,
    }
    return {k: v for k, v in m.items() if v}


REQUIRED = ("room", "outdoor", "outlet", "inlet", "power_w")


def _state_value(state: Any) -> Optional[float]:
    if state is None:
        return None
    s = str(state).strip().lower()
    if s in ("on", "true", "home", "open"):
        return 1.0
    if s in ("off", "false", "not_home", "closed"):
        return 0.0
    try:
        v = float(s)
    except ValueError:
        return None
    return v if np.isfinite(v) else None


def parse_history(raw: List[List[Dict[str, Any]]], entities: Dict[str, str]) -> Dict[str, list]:
    """HA history arrays -> {key: [(timestamp, value), ...]}."""
    by_entity: Dict[str, list] = {}
    for history in raw or []:
        eid = next((r.get("entity_id") for r in history if r.get("entity_id")), None)
        if eid is None:
            continue
        rows = []
        for rec in history:
            ts = rec.get("last_changed") or rec.get("last_updated")
            if ts is None:
                continue
            rows.append((pd.Timestamp(ts).tz_convert("UTC") if pd.Timestamp(ts).tzinfo
                         else pd.Timestamp(ts).tz_localize("UTC"), _state_value(rec.get("state"))))
        by_entity[eid] = rows
    return {key: by_entity.get(eid, []) for key, eid in entities.items()}


def ingest(ha_client: Any, store: pd.DataFrame, now: Optional[datetime] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    now = now or _now()
    entities = entity_map()
    missing = [k for k in REQUIRED if k not in entities]
    if missing:
        return store, {"status": "skipped", "reason": f"entities not configured: {missing}"}
    end = pd.Timestamp(now) - pd.Timedelta(minutes=10)
    window_days = int(config.TWO_NODE_FIT_WINDOW_DAYS)
    if len(store):
        start = store.index.max() - pd.Timedelta(hours=1)
    else:
        start = end - pd.Timedelta(days=window_days + 1)
    start = max(start, end - pd.Timedelta(days=window_days + 7))
    chunks, rows, empty = 0, 0, []
    t = start
    while t < end:
        t_end = min(end, t + pd.Timedelta(days=1))
        raw = ha_client.get_history_bulk(
            list(entities.values()), (t - pd.Timedelta(minutes=10)).to_pydatetime(),
            t_end.to_pydatetime(), timeout=300,
        )
        if raw is None:
            return store, {"status": "error", "reason": f"history request failed at {t.isoformat()}",
                           "chunks": chunks, "rows": rows}
        events = parse_history(raw, entities)
        lacking = [k for k in REQUIRED if not events.get(k)]
        if lacking:
            empty.append({"from": t.isoformat(), "missing": lacking})
        else:
            g = tdd.grid_from_events(events, t, t_end)
            store = upsert(store, g, prefer_new=True)
            rows += len(g)
        chunks += 1
        t = t_end
    return store, {"status": "ok", "from": start.isoformat(), "to": end.isoformat(),
                   "chunks": chunks, "rows": rows, "gaps": empty[:10]}


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
def config_params() -> tn.TwoNodeParams:
    from .two_node_shadow import params_from_config

    return params_from_config()


def load_auto_params() -> Optional[tn.TwoNodeParams]:
    data = _read_json(_path(PARAMS_FILE))
    if not data or "params" not in data:
        return None
    try:
        base = config_params()
        p = replace(base, **{k: float(data["params"][k]) for k in tdd.PARAM_KEYS})
        return p if p.valid() else None
    except (KeyError, TypeError, ValueError):
        return None


def limit_step(new: tn.TwoNodeParams, cur: tn.TwoNodeParams, max_step: float) -> Tuple[tn.TwoNodeParams, Dict[str, float]]:
    """Clip each parameter change to ``max_step`` of max(|current|, scale)."""
    changes, clipped = {}, {}
    for k in tdd.PARAM_KEYS:
        a, b = getattr(cur, k), getattr(new, k)
        lim = max_step * max(abs(a), tdd.PRIOR_SCALE[k])
        d = float(np.clip(b - a, -lim, lim))
        changes[k] = a + d
        if abs(b - a) > lim + 1e-12:
            clipped[k] = round(b, 4)
    return replace(new, **changes), clipped


def fit_once(store: pd.DataFrame, now: Optional[datetime] = None) -> Dict[str, Any]:
    now = pd.Timestamp(now or _now())
    window_days = int(config.TWO_NODE_FIT_WINDOW_DAYS)
    val_days = int(config.TWO_NODE_FIT_VALIDATION_DAYS)
    g = store[store.index >= now - pd.Timedelta(days=window_days)]
    result: Dict[str, Any] = {"ts": now.isoformat(), "status": "rejected", "reasons": [],
                              "reason_codes": []}
    codes = result["reason_codes"]
    if len(g) < tdd.HORIZON + tdd.WARMUP + 50:
        result["reasons"].append("not enough data in store")
        codes.append({"code": "no_data"})
        return result
    end = g.index.max()
    val_from = end - pd.Timedelta(days=val_days)
    train = tdd.Windows(g, tdd.window_starts(g, g.index.min(), val_from))
    val = tdd.Windows(g, tdd.window_starts(g, val_from - pd.Timedelta(hours=8), end))
    fire = tdd.Windows(g, tdd.window_starts(g, g.index.min(), end, with_fireplace=True))
    result.update(data_from=g.index.min().isoformat(), data_to=end.isoformat(),
                  n_train=len(train), n_val=len(val), n_fireplace=len(fire))
    if len(train) < MIN_TRAIN_WINDOWS or len(val) < MIN_VAL_WINDOWS:
        codes.append({"code": "few_windows", "train": len(train), "min_train": MIN_TRAIN_WINDOWS,
                      "val": len(val), "min_val": MIN_VAL_WINDOWS})
        result["reasons"].append(f"too few windows (train {len(train)}/{MIN_TRAIN_WINDOWS}, "
                                 f"validation {len(val)}/{MIN_VAL_WINDOWS})")
        return result

    current = load_auto_params()
    result["current_source"] = "auto" if current is not None else "config"
    current = current or config_params()
    at_values = train.ta.ravel()
    at_range = float(np.percentile(at_values, 95) - np.percentile(at_values, 5))
    fixed = {"u"} if at_range < MIN_AT_RANGE_K else set()
    result.update(at_range_k=round(at_range, 2), fixed=sorted(fixed))

    raw = tdd.fit(train, current, fire, prior=current, prior_weight=PRIOR_WEIGHT,
                  fixed=fixed, x0=current)
    names = [n for n in tdd.FIT_NAMES if n not in fixed]
    # eta = 1 is the physical limit (water leaves at screed temperature) and
    # is reached by every fit so far; it is not a sign of a bad fit.
    hits = tdd.at_bounds(raw, [n for n in names if n != "eta"] + (["gfp"] if len(fire) else []))
    limited, clipped = limit_step(raw, current, float(config.TWO_NODE_FIT_MAX_STEP))

    mae_cur = tdd.metrics(tdd.predict(current, val), val.obs)
    mae_new = tdd.metrics(tdd.predict(limited, val), val.obs)
    curve_cur, curve_new = tdd.heating_curve(current), tdd.heating_curve(limited)
    curve_change = max(abs(curve_new[t] - curve_cur[t]) for t in curve_cur)
    taus = tdd.eigen_time_constants(limited)
    result.update(
        params_raw={k: round(getattr(raw, k), 4) for k in tdd.PARAM_KEYS},
        params_new={k: round(getattr(limited, k), 4) for k in tdd.PARAM_KEYS},
        params_current={k: round(getattr(current, k), 4) for k in tdd.PARAM_KEYS},
        clipped=clipped, bounds_hit=hits,
        val_mae_current={k: round(v[0], 4) for k, v in mae_cur.items()},
        val_mae_new={k: round(v[0], 4) for k, v in mae_new.items()},
        curve_current={str(k): round(v, 2) for k, v in curve_cur.items()},
        curve_new={str(k): round(v, 2) for k, v in curve_new.items()},
        time_constants_h=[round(t, 1) for t in taus],
    )
    reasons = result["reasons"]
    if hits:
        reasons.append(f"parameters at bounds: {hits}")
        codes.append({"code": "bounds", "params": hits})
    if mae_new["4h"][0] > mae_cur["4h"][0] * VAL_TOLERANCE:
        reasons.append(f"validation MAE 4h worse ({mae_new['4h'][0]:.4f} > {mae_cur['4h'][0]:.4f})")
        codes.append({"code": "worse", "new": round(mae_new["4h"][0], 4), "old": round(mae_cur["4h"][0], 4)})
    if curve_change > MAX_CURVE_CHANGE_K:
        reasons.append(f"heating curve changes by {curve_change:.2f} K")
        codes.append({"code": "curve", "change": round(curve_change, 2)})
    if not (0.3 <= taus[0] and taus[1] <= 500.0):
        reasons.append(f"implausible time constants {taus}")
        codes.append({"code": "tau", "taus": [round(t, 2) for t in taus]})
    if not limited.valid():
        reasons.append("invalid parameters")
        codes.append({"code": "invalid"})
    if not reasons:
        result["status"] = "accepted"
        _write_json(_path(PARAMS_FILE), {
            "params": result["params_new"], "accepted_at": now.isoformat(),
            "data_from": result["data_from"], "data_to": result["data_to"],
            "n_train": len(train), "n_val": len(val),
            "val_mae_4h": result["val_mae_new"]["4h"], "val_mae_4h_previous": result["val_mae_current"]["4h"],
            "fixed": result["fixed"], "clipped": clipped,
        })
    return result


# ---------------------------------------------------------------------------
# Run (subprocess entry point)
# ---------------------------------------------------------------------------
def run(do_ingest: bool = True, do_fit: bool = True, ha_client: Any = None) -> Dict[str, Any]:
    os.makedirs(data_dir(), exist_ok=True)
    started = _now()
    summary: Dict[str, Any] = {"started_at": started.isoformat()}
    meta = _read_json(_path(META_FILE)) or {}
    store = load_store()
    if meta and meta.get("version") != tdd.DATA_RULES_VERSION:
        LOGGER.info("Two-node store: data rules changed, rebuilding from HA and seeds")
        store = empty_store()
        for path in glob.glob(os.path.join(_path("seed"), "imported", "*.csv*")):
            shutil.copy(path, _path("seed"))
    store, seeds = import_seeds(store)
    summary["seeds"] = seeds
    if do_ingest:
        if ha_client is None:
            from .ha_client import create_ha_client

            ha_client = create_ha_client()
        store, info = ingest(ha_client, store)
        summary["ingest"] = info
    if seeds or do_ingest:
        save_store(store)
    summary["store_rows"] = int(len(store))
    summary["store_from"] = store.index.min().isoformat() if len(store) else None
    summary["store_to"] = store.index.max().isoformat() if len(store) else None
    if do_fit:
        try:
            summary["fit"] = fit_once(store)
        except Exception as exc:  # pragma: no cover - logged, never fatal
            LOGGER.exception("Two-node fit failed")
            summary["fit"] = {"status": "error", "reasons": [str(exc)],
                              "reason_codes": [{"code": "error", "message": str(exc)}]}
    summary["finished_at"] = _now().isoformat()
    summary["duration_s"] = round((_now() - started).total_seconds(), 1)
    os.makedirs(data_dir(), exist_ok=True)
    with open(_path(HISTORY_FILE), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, default=float) + "\n")
    _write_json(_path(STATUS_FILE), summary)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-ingest", action="store_true", help="only fit on the stored data")
    ap.add_argument("--no-fit", action="store_true", help="only update the store")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                        stream=sys.stdout, force=True)
    summary = run(do_ingest=not args.no_ingest, do_fit=not args.no_fit)
    fit = summary.get("fit") or {}
    LOGGER.info("Two-node nightly run: store %s rows (%s .. %s), fit %s %s",
                summary.get("store_rows"), summary.get("store_from"), summary.get("store_to"),
                fit.get("status"), "; ".join(fit.get("reasons", [])))
    return 0


# ---------------------------------------------------------------------------
# Scheduler (called every cycle from the control loop; never blocks)
# ---------------------------------------------------------------------------
_PROC: Optional[subprocess.Popen] = None


def _due(now_local: datetime, last: Optional[Dict[str, Any]]) -> bool:
    try:
        hh, mm = (int(x) for x in str(config.TWO_NODE_FIT_TIME).split(":", 1))
    except ValueError:
        hh, mm = 3, 15
    if (now_local.hour, now_local.minute) < (hh, mm):
        return False
    return not last or last.get("date") != now_local.date().isoformat()


def maybe_start(now_local: Optional[datetime] = None) -> Optional[str]:
    """Start the nightly run in a low-priority subprocess when it is due.

    Returns a short status string (for logging) or None when nothing happened.
    """
    global _PROC
    if config.TWO_NODE_MODE != "shadow" or not config.TWO_NODE_FIT_ENABLED:
        return None
    if _PROC is not None:
        code = _PROC.poll()
        if code is None:
            return None
        LOGGER.info("Two-node nightly fit finished (rc=%s)", code)
        _PROC = None
    now_local = now_local or datetime.now().astimezone()
    last = _read_json(_path(LAST_RUN_FILE))
    forced = os.path.exists(FLAG_FILE)
    if not forced and not _due(now_local, last):
        return None
    if forced:
        try:
            os.remove(FLAG_FILE)
        except OSError:
            return None
    _write_json(_path(LAST_RUN_FILE), {"date": now_local.date().isoformat(),
                                       "started_at": now_local.isoformat(), "forced": forced})
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        # The child keeps its own copy of the file descriptor; the parent
        # closes its copy right away (long-running control loop).
        with open(_path("fit_run.log"), "a", encoding="utf-8") as log:
            _PROC = subprocess.Popen(
                [sys.executable, "-m", "src.two_node_fit"], cwd=root, stdout=log, stderr=subprocess.STDOUT,
                preexec_fn=(lambda: os.nice(10)) if hasattr(os, "nice") else None,
            )
    except Exception as exc:
        LOGGER.warning("Two-node nightly fit could not start: %s", exc)
        return None
    LOGGER.info("🧱 Two-node nightly fit started (%s)", "manual" if forced else "scheduled")
    return "started"


def status() -> Optional[Dict[str, Any]]:
    return _read_json(_path(STATUS_FILE))


if __name__ == "__main__":
    sys.exit(main())
