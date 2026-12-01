"""Shadow operation of the two-node room + screed model (P3b).

Runs only with ``TWO_NODE_MODE = shadow`` and never changes control:

* **Observer** (every cycle, also blocking / grace / idle): Kalman filter on
  ``[T_room, T_screed, q_dist]`` driven by the measured thermal power.  The
  room temperature is measured; the return temperature measures the screed
  while the heat pump heats the floor.  ``q_dist`` is a slowly adapting
  unexplained heat [kW].
* **Predictions** (heating cycles): room temperature at 1/2/4/8 h for the
  published outlet, next to the legacy trajectory prediction for the same
  outlet.  Due predictions are resolved against measurements.
* **Controller variants** (heating cycles, logged only):
  B = constant outlet with the least comfort-band violation over the P3b
  horizon (forecast outdoor temperature and PV);
  C = cascade: room error -> screed target (steady state + PI), screed target
  -> outlet that moves the screed there in ``TWO_NODE_CASCADE_SLAB_HOURS``.
* **Outputs**: ``two_node_log.jsonl`` next to the unified thermal state file
  and ``sensor.ml_heating_two_node_*``.

Everything is best effort: callers wrap it in try/except.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePath
from typing import Any, Dict, List, Optional

import numpy as np

from . import config
from . import two_node_model as tn

SCHEMA_VERSION = 1
STATE_KEY = "two_node"
LOG_FILE_NAME = "two_node_log.jsonl"
# Parameter sets running in parallel: "config" (add-on options) and "auto"
# (nightly fit, src/two_node_fit.py).  Each has its own observer state and log.
VARIANTS = ("config", "auto")


def state_key(variant: str = "config") -> str:
    return STATE_KEY if variant == "config" else f"{STATE_KEY}_{variant}"


def log_file_name(variant: str = "config") -> str:
    return LOG_FILE_NAME if variant == "config" else f"two_node_{variant}_log.jsonl"
LEADS_H = (1.0, 2.0, 4.0, 8.0)
MAX_GAP_S = 2 * 3600.0           # longer pauses restart the observer
MAX_SUBSTEP_H = tn.STEP_H
OBS_KEEP_S = 9.5 * 3600.0
STATS_KEEP_S = 48 * 3600.0
MAX_OBS_GAP_S = 45 * 60.0        # resolution only between close measurements
SIGMA_ROOM = 0.02                # room sensor noise [K]
SIGMA_RETURN = 0.3               # return temperature as screed measurement [K]
Q_ROOM = 0.005                   # process noise per 10 min [K]
Q_SCREED = 0.02                  # process noise per 10 min [K]
COMFORT_BAND_K = 0.1


def _json_default(obj: Any) -> Any:
    """numpy scalars / arrays in log rows and persisted state."""
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def _num(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _r(value: Any, digits: int = 3) -> Optional[float]:
    v = _num(value)
    return None if v is None else round(v, digits)


def params_from_config(flow_lpm: Optional[float] = None) -> tn.TwoNodeParams:
    p = tn.TwoNodeParams(
        cr=float(config.TWO_NODE_CR), cs=float(config.TWO_NODE_CS),
        r=float(config.TWO_NODE_R), u=float(config.TWO_NODE_U),
        gpv=float(config.TWO_NODE_GPV), bl=float(config.TWO_NODE_BL),
        gfp=float(config.TWO_NODE_GFP), q0=float(config.TWO_NODE_Q0),
        s0=float(config.TWO_NODE_S0), eta=float(config.TWO_NODE_ETA),
        flow_lpm=float(config.TWO_NODE_FLOW_LPM),
        p_max=float(getattr(config, "HEAT_FORECAST_MAX_HEATING_KW", 8.0)),
    )
    return p.with_flow(flow_lpm)


def enabled(climate_mode: Optional[str] = "heating") -> bool:
    return config.TWO_NODE_MODE == "shadow" and climate_mode != "cooling"


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
@dataclass
class Measurement:
    room: Optional[float]
    outdoor: Optional[float]
    outlet: Optional[float]
    inlet: Optional[float]
    power_kw: Optional[float]     # heat into the floor loop (DHW -> 0)
    flow_lpm: Optional[float]
    pv_kw: float
    sun: float
    fireplace: float
    dhw: bool

    @property
    def heating_floor(self) -> bool:
        return (
            not self.dhw and self.outlet is not None and self.inlet is not None
            and self.outlet - self.inlet >= 1.0
        )

    def as_log(self) -> Dict[str, Any]:
        return {
            "room": _r(self.room), "outdoor": _r(self.outdoor, 2),
            "outlet": _r(self.outlet, 2), "inlet": _r(self.inlet, 2),
            "power_kw": _r(self.power_kw), "pv_kw": _r(self.pv_kw),
            "sun": self.sun, "fireplace": self.fireplace, "dhw": self.dhw,
        }


def read_measurement(ha_client: Any, all_states: Any) -> Measurement:
    """Read the observer inputs straight from Home Assistant.

    Works in every route (blocking / grace cycles build no features).  The
    direct thermal power keeps negative defrost values; while DHW is active
    no heat goes into the screed.
    """
    def num(entity: str) -> Optional[float]:
        if not entity:
            return None
        try:
            return _num(ha_client.get_state(entity, all_states))
        except Exception:
            return None

    def flag(entity: str) -> bool:
        if not entity:
            return False
        try:
            return bool(ha_client.get_state(entity, all_states, is_binary=True))
        except Exception:
            return False

    outlet = num(config.ACTUAL_OUTLET_TEMP_ENTITY_ID)
    inlet = num(config.INLET_TEMP_ENTITY_ID)
    flow = num(config.FLOW_RATE_ENTITY_ID)
    dhw = flag(config.DHW_STATUS_ENTITY_ID)
    power_w = num(config.THERMAL_POWER_ENTITY_ID)
    if power_w is not None:
        power = power_w / 1000.0
    elif outlet is not None and inlet is not None:
        power = (flow if flow else config.TWO_NODE_FLOW_LPM) * 4.186 / 60.0 * (outlet - inlet)
    else:
        power = None
    if dhw and power is not None:
        power = 0.0
    pv = num(config.PV_POWER_ENTITY_ID)
    return Measurement(
        room=num(config.INDOOR_TEMP_ENTITY_ID),
        outdoor=num(config.OUTDOOR_TEMP_ENTITY_ID),
        outlet=outlet, inlet=inlet, power_kw=power, flow_lpm=flow,
        pv_kw=max(0.0, pv) / 1000.0 if pv is not None else 0.0,
        sun=1.0 if flag(config.SUN_PROTECTION_ENTITY_ID) else 0.0,
        fireplace=1.0 if flag(config.FIREPLACE_STATUS_ENTITY_ID) else 0.0,
        dhw=dhw,
    )


# ---------------------------------------------------------------------------
# Runtime
# ---------------------------------------------------------------------------
class TwoNodeShadow:
    """Observer, shadow predictions, controller variants, log and stats."""

    def __init__(self, state_manager: Any, log_path: Optional[str] = None, variant: str = "config"):
        self.state_manager = state_manager
        self.variant = variant
        self.key = state_key(variant)
        self.log_path = log_path or default_log_path(state_manager, variant)
        self.state = self._fresh()
        self._log_warned = False
        self._load()

    @staticmethod
    def _fresh() -> Dict[str, Any]:
        return {
            "version": SCHEMA_VERSION, "t": None, "x": None, "P": None,
            "last_input": None, "obs": [], "pending": [], "stats": [],
            "cascade_i": 0.0, "cascade_t": None, "cascade_sat": 0,
        }

    def _load(self) -> None:
        try:
            stored = self.state_manager.get_operational_state().get(self.key)
        except Exception:
            stored = None
        if isinstance(stored, dict) and stored.get("version") == SCHEMA_VERSION:
            for key in self.state:
                if key in stored:
                    self.state[key] = stored[key]

    def persist(self) -> None:
        self.state_manager.update_operational_state(
            **{self.key: json.loads(json.dumps(self.state, default=_json_default))}
        )

    # -- observer ----------------------------------------------------------
    def _matrices(self, p: tn.TwoNodeParams, dt_h: float):
        a = np.array([
            [-(1 / p.r + p.u) / p.cr, 1 / (p.r * p.cr), 1 / p.cr],
            [1 / (p.r * p.cs), -1 / (p.r * p.cs), 0.0],
            [0.0, 0.0, 0.0],
        ])
        f = np.eye(3) + a * dt_h
        scale = dt_h / tn.STEP_H
        sigma_qd = float(config.TWO_NODE_DISTURBANCE_SIGMA_KW)
        q = np.diag([Q_ROOM ** 2, Q_SCREED ** 2, sigma_qd ** 2]) * scale
        return f, q

    def _reset(self, now: float, m: Measurement, p: tn.TwoNodeParams) -> bool:
        if m.room is None:
            return False
        if m.inlet is not None and m.heating_floor:
            screed, var = m.inlet + p.s0, 0.5 ** 2
        else:
            # no circulation information: assume steady state for this room
            screed = tn.steady_state(p, m.room, m.outdoor if m.outdoor is not None else 5.0, p.q0)["slab"]
            var = 2.0 ** 2
        self.state.update(
            t=float(now), x=[float(m.room), float(screed), 0.0],
            P=np.diag([SIGMA_ROOM ** 2, var, 0.3 ** 2]).tolist(),
            last_input=None, cascade_t=None,
        )
        logging.info("Two-node observer (re)started: room %.2f °C, screed %.2f °C", m.room, screed)
        return True

    def observe(
        self, now: float, m: Measurement, p: tn.TwoNodeParams,
        interval_power_kw: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Propagate with the previous inputs, then correct with ``m``.

        ``interval_power_kw`` is the mean heat into the floor over the
        interval since the last update (from the HA history of the thermal
        power).  Without it the reading of the previous update is held, which
        misses or overweights short defrosts.
        """
        last_t = self.state.get("t")
        if self.state.get("x") is None or last_t is None or now - last_t > MAX_GAP_S or now < last_t:
            restarted = self._reset(now, m, p)
            self._record_obs(now, m)
            return {"status": "restarted" if restarted else "no_room_temperature"}
        if now - last_t < 1.0:
            return {"status": "duplicate"}
        x = np.array(self.state["x"], dtype=float)
        cov = np.array(self.state["P"], dtype=float)
        inp = self.state.get("last_input") or {}
        ta = _num(inp.get("outdoor"))
        ta = ta if ta is not None else (m.outdoor if m.outdoor is not None else 5.0)
        power = _num(interval_power_kw)
        power_source = "interval_mean"
        if power is None:
            power = _num(inp.get("power_kw"))
            power_source = "held_reading"
        power = power if power is not None else 0.0
        gain = float(tn.gains_kw(p, inp.get("pv_kw", 0.0), inp.get("sun", 0.0), inp.get("fireplace", 0.0)))
        remaining = (now - last_t) / 3600.0
        while remaining > 1e-9:
            dt = min(MAX_SUBSTEP_H, remaining)
            f, q = self._matrices(p, dt)
            tr, ts = tn.step(p, x[0], x[1], ta, gain + x[2], power, dt)
            x = np.array([tr, ts, x[2]])
            cov = f @ cov @ f.T + q
            remaining -= dt
        h_rows, z, r_diag = [], [], []
        if m.room is not None:
            h_rows.append([1.0, 0.0, 0.0]); z.append(m.room); r_diag.append(SIGMA_ROOM ** 2)
        if m.heating_floor:
            h_rows.append([0.0, 1.0, 0.0]); z.append(m.inlet + p.s0); r_diag.append(SIGMA_RETURN ** 2)
        innovation = None
        if h_rows:
            h = np.array(h_rows)
            s = h @ cov @ h.T + np.diag(r_diag)
            k = cov @ h.T @ np.linalg.inv(s)
            innovation = (np.array(z) - h @ x)
            x = x + k @ innovation
            cov = (np.eye(3) - k @ h) @ cov
            cov = 0.5 * (cov + cov.T)
        x[2] = float(np.clip(x[2], -3.0, 3.0))
        self.state.update(t=float(now), x=x.tolist(), P=cov.tolist(), last_input=m.as_log())
        self._record_obs(now, m)
        return {
            "status": "ok", "innovation_room": _r(innovation[0], 4) if innovation is not None and m.room is not None else None,
            "screed_measured": bool(m.heating_floor),
            "power_kw": _r(power, 3), "power_source": power_source,
        }

    def _record_obs(self, now: float, m: Measurement) -> None:
        if self.state.get("x") is not None and self.state.get("last_input") is None:
            self.state["last_input"] = m.as_log()
        if m.room is not None:
            obs = self.state["obs"]
            if not obs or now > obs[-1][0]:
                obs.append([float(now), float(m.room)])
        cutoff = now - OBS_KEEP_S
        self.state["obs"] = [o for o in self.state["obs"] if o[0] >= cutoff]

    # -- resolution of due predictions --------------------------------------
    def _interp(self, ts: float) -> Optional[float]:
        obs = self.state["obs"]
        for a, b in zip(obs, obs[1:]):
            if a[0] <= ts <= b[0]:
                if b[0] - a[0] > MAX_OBS_GAP_S:
                    return None
                f = (ts - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 1.0
                return a[1] + f * (b[1] - a[1])
        return None

    def resolve(self, now: float) -> List[Dict[str, Any]]:
        rows, keep = [], []
        for pend in self.state["pending"]:
            open_leads = []
            for lead in pend["open"]:
                due = pend["ts"] + float(lead) * 3600.0
                if now < due:
                    open_leads.append(lead)
                    continue
                actual = self._interp(due)
                if actual is None and now - due <= MAX_OBS_GAP_S:
                    open_leads.append(lead)
                    continue
                pred = pend["pred"].get(lead) or {}
                row = {
                    "v": SCHEMA_VERSION, "type": "resolved", "ts": _iso(due),
                    "made_ts": _iso(pend["ts"]), "lead_h": float(lead),
                    "outlet": pend.get("outlet"), "actual": _r(actual),
                    "p3b": pred.get("p3b"), "p3b_nodist": pred.get("p3b_nodist"),
                    "p3b_constdist": pred.get("p3b_constdist"),
                    "legacy": pred.get("legacy"),
                }
                for key in ("p3b", "p3b_nodist", "p3b_constdist", "legacy"):
                    v = _num(pred.get(key))
                    row[f"e_{key}"] = _r(actual - v, 4) if actual is not None and v is not None else None
                if actual is not None:
                    self.state["stats"].append([due, float(lead), row["e_p3b"], row["e_legacy"]])
                rows.append(row)
            if open_leads:
                pend["open"] = open_leads
                keep.append(pend)
        self.state["pending"] = keep[-80:]
        cutoff = now - STATS_KEEP_S
        self.state["stats"] = [s for s in self.state["stats"] if s[0] >= cutoff]
        for row in rows:
            self._log(row)
        return rows

    def accuracy(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for lead in LEADS_H:
            sel = [s for s in self.state["stats"] if s[1] == lead]
            for idx, name in ((2, "p3b"), (3, "legacy")):
                errs = [abs(s[idx]) for s in sel if s[idx] is not None]
                out[f"mae_{name}_{lead:g}h"] = _r(float(np.mean(errs)), 4) if errs else None
                out[f"n_{name}_{lead:g}h"] = len(errs)
        return out

    # -- planning (heating cycles) ---------------------------------------------
    def plan(
        self, now: float, m: Measurement, p: tn.TwoNodeParams, features: Dict[str, Any],
        published_outlet: Optional[float], target: Optional[float],
        legacy_simulate: Any = None, bounds: tuple = (20.0, 35.0),
    ) -> Dict[str, Any]:
        if self.state.get("x") is None or m.room is None or target is None:
            return {"status": "not_ready"}
        x = self.state["x"]
        horizon_h = max(2, int(config.TWO_NODE_HORIZON_HOURS))
        n = int(round(horizon_h / tn.STEP_H))
        ta, gain0 = self._horizon_inputs(p, m, features, horizon_h, n)
        # The estimated unexplained heat (people, open windows, ...) is not
        # assumed to last for the whole horizon: it decays with
        # TWO_NODE_DISTURBANCE_DECAY_HOURS (0 = held constant).
        decay = disturbance_profile(n)
        gain = gain0 + x[2] * decay
        gains = {"decay": gain, "const": gain0 + x[2], "none": gain0}
        lo, hi = float(bounds[0]), float(bounds[1])

        def sim(outlet, dist="decay"):
            tr, ts = tn.simulate(p, m.room, x[1], ta, gains[dist], outlet=outlet)
            return tr, ts

        row: Dict[str, Any] = {
            "v": SCHEMA_VERSION, "type": "cycle", "ts": _iso(now),
            "meas": m.as_log(), "state": {
                "room": _r(x[0]), "screed": _r(x[1]), "dist_kw": _r(x[2], 4),
                "dist_decay_h": _r(config.TWO_NODE_DISTURBANCE_DECAY_HOURS, 2),
                "sd_screed": _r(math.sqrt(max(0.0, self.state["P"][1][1])), 3),
            },
            "target": _r(target, 2), "horizon_h": horizon_h,
            "params": {k: _r(v, 4) for k, v in p.as_dict().items()},
        }
        # A: published outlet (current controller)
        pred = {}
        if published_outlet is not None:
            tr, _ = sim(np.full(n, published_outlet))
            tr_nd, _ = sim(np.full(n, published_outlet), dist="none")
            tr_cd, _ = sim(np.full(n, published_outlet), dist="const")
            legacy = _legacy_leads(legacy_simulate, published_outlet)
            for lead in LEADS_H:
                k = int(round(lead / tn.STEP_H)) - 1
                if k < n:
                    pred[f"{lead:g}"] = {
                        "p3b": _r(tr[k], 4), "p3b_nodist": _r(tr_nd[k], 4),
                        "p3b_constdist": _r(tr_cd[k], 4),
                        "legacy": legacy.get(lead),
                    }
            row["A"] = {"outlet": _r(published_outlet, 2), "pred": pred,
                        "min": _r(tr.min()), "max": _r(tr.max()), "end": _r(tr[-1])}
            self.state["pending"].append({
                "ts": float(now), "outlet": _r(published_outlet, 2), "pred": pred,
                "open": [k for k in pred],
            })
        # B: best constant outlet over the horizon
        row["B"] = self._controller_b(p, m, x, ta, gain, n, target, lo, hi, published_outlet)
        # C: cascade over the screed
        row["C"] = self._controller_c(now, p, m, x, ta, gain, n, target, lo, hi)
        self._log(row)
        return row

    def _horizon_inputs(self, p, m: Measurement, f: Dict[str, Any], horizon_h: int, n: int):
        outdoor_now = m.outdoor if m.outdoor is not None else _num(f.get("outdoor_temp")) or 5.0
        ta_h = [outdoor_now] + [
            _num(f.get(f"temp_forecast_{h}h")) for h in range(1, horizon_h + 1)
        ]
        ta_h = _fill(ta_h)
        pv_now = _num(f.get("pv_now_electrical"))
        pv_h = [m.pv_kw * 1000.0 if pv_now is None else pv_now] + [
            _num(f.get(f"pv_forecast_electrical_{h}h", f.get(f"pv_forecast_{h}h")))
            for h in range(1, horizon_h + 1)
        ]
        pv_h = [max(0.0, v) for v in _fill(pv_h)]
        ta = tn.hourly_to_steps(ta_h, n)
        pv = tn.hourly_to_steps(pv_h, n) / 1000.0
        fire_steps = int(round(float(getattr(config, "HEAT_FORECAST_FIREPLACE_DURATION_H", 3.5)) / tn.STEP_H))
        fire = np.zeros(n)
        if m.fireplace:
            fire[:fire_steps] = 1.0
        gain = tn.gains_kw(p, pv, m.sun, fire)
        return ta, gain

    def _controller_b(self, p, m, x, ta, gain, n, target, lo, hi, baseline):
        cands = np.round(np.arange(math.ceil(lo * 10), math.floor(hi * 10) + 1) / 10.0, 1)
        out = np.repeat(cands[:, None], n, axis=1)
        tr, _ = tn.simulate(p, np.full(len(cands), m.room), np.full(len(cands), x[1]),
                            np.broadcast_to(ta, out.shape), np.broadcast_to(gain, out.shape),
                            outlet=out)
        under = np.maximum(target - COMFORT_BAND_K - tr, 0.0)
        over = np.maximum(tr - target - COMFORT_BAND_K, 0.0)
        cost = ((under ** 2 + over ** 2).sum(axis=1)) * tn.STEP_H
        base = baseline if baseline is not None else (lo + hi) / 2
        above = m.room > target + COMFORT_BAND_K
        order = np.lexsort((cands, cands if above else np.abs(cands - base), np.round(cost, 9)))
        i = int(order[0])
        return {"outlet": float(cands[i]), "cost": _r(cost[i], 5),
                "min": _r(tr[i].min()), "max": _r(tr[i].max()), "end": _r(tr[i][-1]),
                "rt_4h": _r(tr[i][min(23, n - 1)])}

    def _controller_c(self, now, p, m, x, ta, gain, n, target, lo, hi):
        # Feed-forward only over the window the screed can still act on
        # (2 x screed time): averaging over the whole horizon would let
        # tomorrow's midday sun lower the screed target in the night.
        slab_hours = max(0.5, float(config.TWO_NODE_CASCADE_SLAB_HOURS))
        n_ff = max(1, min(n, int(round(2 * slab_hours / tn.STEP_H))))
        ta_avg, gain_avg = float(np.mean(ta[:n_ff])), float(np.mean(gain[:n_ff]))
        ss = tn.steady_state(p, target, ta_avg, gain_avg)
        err = target - m.room
        kp = float(config.TWO_NODE_CASCADE_KP)
        # Integral action is off by default (Ti = 0): the observer's
        # disturbance estimate already removes steady offsets, and in shadow
        # operation an integrator would wind up on the errors of the real
        # controller, which C cannot influence.
        ti = float(config.TWO_NODE_CASCADE_TI_HOURS)
        last = self.state.get("cascade_t")
        dt_h = min(0.5, max(0.0, (now - last) / 3600.0)) if last else 0.0
        integ = float(self.state.get("cascade_i") or 0.0)
        sat = int(self.state.get("cascade_sat") or 0)
        frozen = bool(m.fireplace or (sat > 0 and err > 0) or (sat < 0 and err < 0))
        if ti > 0 and kp > 0:
            if not frozen:
                integ += err * dt_h
            limit = 2.0 * ti / kp
            integ = float(np.clip(integ, -limit, limit))
            i_part = integ / ti
        else:
            integ, i_part = 0.0, 0.0
        slab_target = ss["slab"] + kp * (err + i_part)
        power = p.cs * (slab_target - x[1]) / slab_hours + (x[1] - m.room) / p.r
        power_c = float(np.clip(power, 0.0, p.p_max))
        outlet = x[1] + power_c / p.kw if power_c > 0 and p.kw > 0 else x[1]
        clamped = float(np.clip(outlet, lo, hi))
        sat = 1 if outlet > hi else (-1 if outlet < lo and power_c > 0 else 0)
        self.state.update(cascade_i=integ, cascade_t=float(now), cascade_sat=sat)
        tr, _ = tn.simulate(p, m.room, x[1], ta, gain, outlet=np.full(n, clamped))
        return {
            "outlet": _r(clamped, 2), "outlet_raw": _r(outlet, 2), "slab_target": _r(slab_target),
            "slab_steady": _r(ss["slab"]), "outlet_steady": _r(ss["outlet"], 2),
            "power_kw": _r(power_c), "integral_kh": _r(integ, 4), "frozen": frozen,
            "hp_off": power_c <= 0.0,
            "rt_4h_const": _r(tr[min(23, n - 1)]), "end_const": _r(tr[-1]),
        }

    # -- log -----------------------------------------------------------------
    def _log(self, row: Dict[str, Any]) -> None:
        if not self.log_path:
            return
        try:
            max_bytes = int(float(config.TWO_NODE_LOG_MAX_MB) * 1024 * 1024)
            if max_bytes > 0 and os.path.exists(self.log_path) and os.path.getsize(self.log_path) > max_bytes:
                os.replace(self.log_path, self.log_path + ".1")
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, separators=(",", ":"), default=_json_default) + "\n")
        except Exception as exc:
            if not self._log_warned:
                logging.warning("two-node log not writable: %s", exc)
                self._log_warned = True


def disturbance_profile(n: int) -> np.ndarray:
    """Weight of the current disturbance estimate for each simulation step."""
    tau = float(getattr(config, "TWO_NODE_DISTURBANCE_DECAY_HOURS", 0.0) or 0.0)
    if tau <= 0:
        return np.ones(n)
    t_mid = (np.arange(n) + 0.5) * tn.STEP_H
    return np.exp(-t_mid / tau)


def _fill(values: List[Optional[float]]) -> List[float]:
    """Forward-fill missing hourly forecast values (first value is known)."""
    out, last = [], None
    for v in values:
        last = v if v is not None else last
        out.append(last if last is not None else 0.0)
    return out


def _legacy_leads(simulate: Any, outlet: float) -> Dict[float, Optional[float]]:
    if simulate is None:
        return {}
    try:
        traj = list(simulate(float(outlet)))
    except Exception:
        return {}
    out = {}
    for lead in LEADS_H:
        k = int(round(lead / tn.STEP_H)) - 1
        out[lead] = _r(traj[k], 4) if 0 <= k < len(traj) else None
    return out


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(timespec="seconds")


def default_log_path(state_manager: Any, variant: str = "config") -> Optional[str]:
    state_file = getattr(state_manager, "state_file", None)
    if not isinstance(state_file, (str, PurePath)) or not str(state_file):
        return None
    return os.path.join(os.path.dirname(str(state_file)) or ".", log_file_name(variant))


_RUNTIMES: Dict[str, TwoNodeShadow] = {}


def get_runtime(state_manager: Any, variant: str = "config") -> TwoNodeShadow:
    key = f"{getattr(state_manager, 'state_file', id(state_manager))}#{variant}"
    rt = _RUNTIMES.get(key)
    if rt is None or rt.state_manager is not state_manager:
        rt = TwoNodeShadow(state_manager, variant=variant)
        _RUNTIMES[key] = rt
    return rt


_AUTO_CACHE: Dict[str, Any] = {"mtime": None, "params": None}


def params_for(variant: str, flow_lpm: Optional[float] = None) -> Optional[tn.TwoNodeParams]:
    """Parameter set of a variant; ``None`` when the auto set does not exist yet."""
    if variant == "config":
        return params_from_config(flow_lpm)
    from . import two_node_fit

    path = os.path.join(two_node_fit.data_dir(), two_node_fit.PARAMS_FILE)
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    if _AUTO_CACHE["mtime"] != mtime:
        _AUTO_CACHE.update(mtime=mtime, params=two_node_fit.load_auto_params())
    p = _AUTO_CACHE["params"]
    return p.with_flow(flow_lpm) if p is not None else None


def active_variants(flow_lpm: Optional[float] = None) -> Dict[str, tn.TwoNodeParams]:
    out = {}
    for v in VARIANTS:
        p = params_for(v, flow_lpm)
        if p is not None:
            out[v] = p
    return out


def published_variant(available) -> str:
    want = str(getattr(config, "TWO_NODE_PARAMS_SOURCE", "config"))
    return want if want in available else "config"


def _epoch(t: Any) -> float:
    return t.timestamp() if hasattr(t, "timestamp") else float(t)


def _hold(events: List[tuple], t: float) -> Optional[float]:
    """Zero-order hold value at epoch ``t`` (None before the first event)."""
    value = None
    for ts, v in events:
        if ts > t:
            break
        value = v
    return value


def hold_mean(power_events: List[tuple], dhw_events: List[tuple], since: float,
              until: float) -> Optional[float]:
    """Exact time-weighted mean [kW] of the held power over [since, until).

    DHW time counts as no heat into the floor; unknown power is left out
    (None when more than half of the interval is unknown).  Exact
    integration instead of minute samples: rounding the interval to whole
    minutes added a minute at the edges (11 instead of 10 samples).
    """
    pw = sorted((_epoch(t), v) for t, v in power_events)
    dh = sorted((_epoch(t), v) for t, v in dhw_events)
    cuts = sorted({since, until} | {t for t, _ in pw + dh if since < t < until})
    energy = known = 0.0
    for a, b in zip(cuts, cuts[1:]):
        p = _hold(pw, a)
        if p is None or not math.isfinite(p):
            continue
        d = _hold(dh, a)
        energy += (0.0 if d is not None and d > 0.5 else p / 1000.0) * (b - a)
        known += b - a
    if known < 0.5 * (until - since):
        return None
    return energy / known


def interval_mean_power(
    ha_client: Any, since: float, until: float,
) -> Optional[float]:
    """Mean heat into the floor [kW] over (since, until] from HA history.

    Zero-order hold of the thermal power with DHW minutes set to 0 (same rule
    as the nightly ingest).  ``None`` when the history is not available.
    """
    if not config.THERMAL_POWER_ENTITY_ID or until - since < 60 or until - since > MAX_GAP_S:
        return None
    try:
        from .two_node_fit import parse_history

        entities = {"power_w": config.THERMAL_POWER_ENTITY_ID}
        if config.DHW_STATUS_ENTITY_ID:
            entities["dhw"] = config.DHW_STATUS_ENTITY_ID
        start = datetime.fromtimestamp(since, tz=timezone.utc)
        end = datetime.fromtimestamp(until, tz=timezone.utc)
        raw = ha_client.get_history_bulk(list(entities.values()), start, end, timeout=15)
        if not raw:
            return None
        ev = parse_history(raw, entities)
        if not ev.get("power_w"):
            return None
        return hold_mean(ev["power_w"], ev.get("dhw") or [], since, until)
    except Exception:
        logging.debug("Two-node interval power unavailable", exc_info=True)
        return None
