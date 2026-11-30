"""Persistent level-bias correction for the thermal trajectory model.

Problem
-------
The trajectory simulation (``predict_thermal_trajectory``) relaxes the room
towards a physics equilibrium temperature.  When that equilibrium is biased
(e.g. PV gain or outlet effectiveness over-estimated) the model keeps promising
"target reached in ~2 h" while the room barely moves.  The 10-minute
prediction feedback used for learning is far too small to see this level error.

What this module does
---------------------
* After every heating cycle it stores the *raw* (uncorrected) trajectory values
  at fixed lead times (0.5 / 1 / 2 / 3 h) together with the sensitivity of the
  prediction to an equilibrium offset.
* When a lead time has elapsed it compares the raw prediction with the measured
  room temperature and converts the residual into an equilibrium offset
  ``delta_eq_k`` (K) via an EMA.  Residuals are defined in the time domain, so
  they do not depend on the (changing) trajectory horizon / number of steps.
* ``delta_eq_k`` is persisted in ``operational_state["trajectory_bias"]`` of the
  unified thermal state file and survives restarts.
* Every cycle and every resolved prediction is appended to a JSONL log
  (``trajectory_bias_log.jsonl``) in the same directory as the unified thermal
  state file, so parameters (alpha, cap, ...) can be evaluated offline over
  several days with ``scripts/analyze_trajectory_bias.py``.

Modes (``TRAJECTORY_BIAS_MODE``)
--------------------------------
``off``     nothing happens.
``shadow``  (default) bias is learned and logged, including what-if outlets
            with and without bias, but the control path is NOT changed.
``apply``   the learned offset is added to the equilibrium temperature of every
            trajectory simulation (binary search, Newton correction, selector).

Everything here is best effort: callers wrap it in try/except so a failure can
never break the control loop.
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import PurePath
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import config

SCHEMA_VERSION = 1
STATE_KEY = "trajectory_bias"
LOG_FILE_NAME = "trajectory_bias_log.jsonl"

# Lead times (hours) at which raw predictions are stored and later resolved.
LEADS_H: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0)
# Equilibrium offset used to measure the prediction sensitivity d(T_lead)/d(delta).
PROBE_K = -0.5
# Pending predictions / observations older than this are dropped.
MAX_AGE_S = 4.5 * 3600.0
# Largest gap between two observations that may still be interpolated.
MAX_OBS_GAP_S = 45 * 60.0
# Minimum share of a window in which the HP ran.  The simulation assumes a
# running HP, so HP-off windows are normally not a level error ...
MIN_HP_FRACTION = 0.8
# ... except when the room cools down unnoticed: it ends at least this far
# below the target, colder than at the start and colder than predicted.  Such
# windows are learned so that the outlet request rises and the HP starts again.
HP_OFF_MIN_DEFICIT_K = 0.1
# ... the window has no observation hole longer than this (blocking / defrost
# cycles record no observations, so such windows are not representative) ...
MAX_WINDOW_GAP_S = 45 * 60.0
# ... and the published setpoints stayed this close to the one assumed (on
# average, and no single one further away than the second limit).
MAX_SETPOINT_DEV_K = 0.8
MAX_SETPOINT_PEAK_DEV_K = 2.0
# Residuals with a smaller sensitivity than this are noisier (error / sens) and
# get a proportionally smaller weight.
SENSITIVITY_REF = 0.3
# Outlet step (K) between consecutive cycles that counts as a setpoint shift.
SETPOINT_STEP_K = 0.5
# Minimum |sensitivity| for converting a residual into an equilibrium offset.
MIN_SENSITIVITY = 0.02

SimulateFn = Callable[[float, float], List[float]]


# ---------------------------------------------------------------------------
# Small helpers (pure, unit-tested)
# ---------------------------------------------------------------------------
def _num(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _r(value: Optional[float], digits: int = 4) -> Optional[float]:
    """Round for the log/state; NaN/inf become None (valid JSON)."""
    number = _num(value)
    return None if number is None else round(number, digits)


def _lead_key(lead_h: float) -> str:
    return f"{lead_h:g}"


def fit_lead_key() -> str:
    """Configured fit lead, snapped to the nearest stored lead time.

    A value outside ``LEADS_H`` (e.g. 1.5) would otherwise silently never fit.
    """
    wanted = _num(getattr(config, "TRAJECTORY_BIAS_FIT_LEAD_H", 1.0)) or 1.0
    return _lead_key(min(LEADS_H, key=lambda lead: abs(lead - wanted)))


def lead_values(
    start_temp: float,
    trajectory: List[float],
    step_minutes: float,
    leads_h: Tuple[float, ...] = LEADS_H,
) -> Dict[str, float]:
    """Trajectory value at fixed lead times (linear interpolation).

    ``trajectory[i]`` is the temperature after ``(i + 1) * step_minutes``;
    ``start_temp`` is the temperature at t = 0.  Leads beyond the horizon are
    omitted, which makes the result independent of the number of steps.
    """
    out: Dict[str, float] = {}
    if not trajectory or step_minutes <= 0:
        return out
    times_h = [0.0] + [(i + 1) * step_minutes / 60.0 for i in range(len(trajectory))]
    temps = [float(start_temp)] + [float(v) for v in trajectory]
    for lead in leads_h:
        if lead > times_h[-1] + 1e-9:
            continue
        for i in range(1, len(times_h)):
            if lead <= times_h[i] + 1e-9:
                span = times_h[i] - times_h[i - 1]
                frac = (lead - times_h[i - 1]) / span if span > 0 else 1.0
                out[_lead_key(lead)] = temps[i - 1] + frac * (temps[i] - temps[i - 1])
                break
    return out


def interpolate_obs(obs: List[List[float]], ts: float) -> Optional[float]:
    """Linear interpolation of the room temperature at ``ts``.

    ``obs`` is a time-ordered list of ``[ts, temp, ...]``.  Returns ``None`` when
    ``ts`` is outside the series or the bracketing samples are too far apart.
    """
    for i in range(1, len(obs)):
        t0, t1 = obs[i - 1][0], obs[i][0]
        if t0 <= ts <= t1:
            if t1 - t0 > MAX_OBS_GAP_S:
                return None
            if t1 == t0:
                return float(obs[i][1])
            frac = (ts - t0) / (t1 - t0)
            return float(obs[i - 1][1] + frac * (obs[i][1] - obs[i - 1][1]))
    return None


def bisect_outlet(
    simulate: SimulateFn,
    bias_k: float,
    target: float,
    low: float,
    high: float,
    tolerance: float = 0.01,
    max_iter: int = 24,
) -> Tuple[float, str]:
    """Outlet whose horizon-end temperature equals ``target``.

    Mirrors the zero-crossing logic of the production binary search (the
    early-comfort part of the objective is intentionally ignored so the what-if
    values are comparable between runs).  Returns ``(outlet, status)`` with
    status in ``ok`` / ``upper_bound`` / ``lower_bound``.
    """
    if high <= low:
        return float(low), "lower_bound"
    end_high = simulate(high, bias_k)[-1]
    if end_high < target:
        return float(high), "upper_bound"
    end_low = simulate(low, bias_k)[-1]
    if end_low > target:
        return float(low), "lower_bound"
    lo, hi = float(low), float(high)
    mid = (lo + hi) / 2.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        end = simulate(mid, bias_k)[-1]
        if abs(end - target) < tolerance:
            break
        if end < target:
            lo = mid
        else:
            hi = mid
    return mid, "ok"


def update_offset(
    delta: float,
    n_fit: int,
    residual_k: float,
    sensitivity: float,
    alpha: float,
    cap: float,
    weighted: bool = True,
) -> Tuple[float, float]:
    """
    One estimator step.  Returns ``(new_delta, measured_delta)``.

    Also used by the offline replay, so both apply the same rule.
    """
    measured = max(-2.0 * cap, min(2.0 * cap, residual_k / sensitivity))
    weight = max(alpha, 1.0 / (n_fit + 1))
    if weighted:
        weight *= min(1.0, abs(sensitivity) / SENSITIVITY_REF)
    new_delta = delta + weight * (measured - delta)
    return max(-cap, min(cap, new_delta)), measured


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
class TrajectoryBiasTracker:
    """Learns, persists and logs the equilibrium level bias."""

    def __init__(self, state_manager: Any, log_path: Optional[str] = None):
        self.state_manager = state_manager
        self.log_path = log_path or default_log_path(state_manager)
        self.state: Dict[str, Any] = self._fresh_state()
        # True once the unified state holds our entry.
        self._synced = False
        self._load()
        self._dropped_log_warning = False

    # -- state ------------------------------------------------------------
    @staticmethod
    def _fresh_state() -> Dict[str, Any]:
        return {
            "version": SCHEMA_VERSION,
            "delta_eq_k": 0.0,
            "n_fit": 0,
            "last_valid_ts": None,
            "last_decay_ts": None,
            "updated_at": None,
            "pending": [],
            "obs": [],
            "setpoints": [],
            "blocked": [],
            "last_fit_end": None,
        }

    def _load(self) -> None:
        try:
            stored = self.state_manager.get_operational_state().get(STATE_KEY)
        except Exception:
            stored = None
        if not isinstance(stored, dict) or stored.get("version") != SCHEMA_VERSION:
            return
        for key in self.state:
            if key in stored:
                self.state[key] = stored[key]
        self.state["delta_eq_k"] = _num(self.state.get("delta_eq_k")) or 0.0
        self.state["n_fit"] = int(_num(self.state.get("n_fit")) or 0)
        self._synced = True
        for key in ("pending", "obs", "setpoints", "blocked"):
            if not isinstance(self.state.get(key), list):
                self.state[key] = []

    def persist(self) -> None:
        """Stage the state in the unified state; ``save_state`` writes the file."""
        self.state["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.state_manager.update_operational_state(
            **{STATE_KEY: json.loads(json.dumps(self.state))}
        )
        self._synced = True

    def _drop_if_reset(self) -> None:
        """Forget the offset after a recalibration or learning-state reset."""
        if not self._synced:
            return
        try:
            stored = self.state_manager.get_operational_state()
        except Exception:
            return
        if STATE_KEY not in stored:
            logging.info("Trajectory bias: model state was reset, starting over")
            self.state = self._fresh_state()
            self._synced = False

    def mark_blocked(self, now: float) -> None:
        """Note that DHW / disinfection / boost interrupted heating."""
        self._drop_if_reset()
        cutoff = now - MAX_AGE_S
        self.state["blocked"] = [
            t for t in self.state["blocked"] if t >= cutoff
        ] + [float(now)]

    # -- parameters -------------------------------------------------------
    @property
    def delta_est(self) -> float:
        return float(self.state["delta_eq_k"])

    @property
    def n_fit(self) -> int:
        return int(self.state["n_fit"])

    def delta_used(self) -> float:
        """Offset that is applied (or evaluated in shadow mode)."""
        if self.n_fit < int(config.TRAJECTORY_BIAS_MIN_SAMPLES):
            return 0.0
        cap = float(config.TRAJECTORY_BIAS_CAP_K)
        return max(-cap, min(cap, self.delta_est))

    # -- logging ----------------------------------------------------------
    def _log(self, row: Dict[str, Any]) -> None:
        if not self.log_path:
            return
        try:
            max_bytes = int(float(config.TRAJECTORY_BIAS_LOG_MAX_MB) * 1024 * 1024)
            if (
                max_bytes > 0
                and os.path.exists(self.log_path)
                and os.path.getsize(self.log_path) > max_bytes
            ):
                os.replace(self.log_path, self.log_path + ".1")
            os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        except Exception as exc:  # never break control for a log line
            if not self._dropped_log_warning:
                logging.warning("trajectory bias log not writable: %s", exc)
                self._dropped_log_warning = True

    @staticmethod
    def _iso(epoch: float) -> str:
        return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(timespec="seconds")

    # -- cycle start: observe, resolve, learn -------------------------------
    def begin_cycle(
        self,
        now: float,
        indoor: Optional[float],
        hp_on: bool,
        fireplace_on: bool,
        model: Any = None,
        cycle: int = 0,
    ) -> Dict[str, Any]:
        """Register the new observation, resolve due predictions, update delta.

        Sets ``model.eq_bias_k`` (0 unless mode == apply) and returns a summary.
        """
        mode = str(config.TRAJECTORY_BIAS_MODE)
        self._drop_if_reset()
        indoor_f = _num(indoor)
        # Clock stepped backwards (NTP / restore): entries from the "future"
        # could never resolve and would break the time-ordered interpolation.
        future = now + 120.0
        self.state["obs"] = [o for o in self.state["obs"] if o[0] <= future]
        self.state["setpoints"] = [s for s in self.state["setpoints"] if s[0] <= future]
        self.state["pending"] = [p for p in self.state["pending"] if p.get("ts", 0.0) <= future]
        self.state["blocked"] = [t for t in self.state["blocked"] if t <= future]
        if (self.state["last_fit_end"] or 0.0) > future:
            self.state["last_fit_end"] = None
        self._append_obs(now, indoor_f, hp_on, fireplace_on)

        resolved = self._resolve_due(now)
        self._decay_if_stale(now)

        used = self.delta_used()
        if model is not None:
            model.eq_bias_k = used if mode == "apply" else 0.0
        return {
            "resolved": resolved,
            "delta_est": self.delta_est,
            "delta_used": used,
            "n_fit": self.n_fit,
            "mode": mode,
        }

    def _append_obs(
        self,
        now: float,
        indoor: Optional[float],
        hp_on: bool,
        fireplace_on: bool,
    ) -> None:
        last_ts = self.state["obs"][-1][0] if self.state["obs"] else None
        if indoor is not None and (last_ts is None or now > last_ts):
            self.state["obs"].append(
                [float(now), indoor, 1 if hp_on else 0, 1 if fireplace_on else 0]
            )
        cutoff = now - MAX_AGE_S
        self.state["obs"] = [o for o in self.state["obs"] if o[0] >= cutoff]
        self.state["setpoints"] = [s for s in self.state["setpoints"] if s[0] >= cutoff]

    def observe(
        self,
        now: float,
        indoor: Optional[float],
        hp_on: bool,
        fireplace_on: bool = False,
    ) -> None:
        """Record a room temperature in a cycle that does not plan.

        Blocking (defrost / DHW), grace and idle cycles still measure the room.
        Without these samples every defrost or DHW run leaves an observation
        hole, and windows across it are dropped (``no_observation`` /
        ``obs_gap``) exactly in the cold, defrost-heavy nights where the level
        bias matters most.  Nothing is resolved or fitted here; that happens
        at the next planning cycle.  DHW windows stay excluded via
        :meth:`mark_blocked`.
        """
        self._drop_if_reset()
        self._append_obs(now, _num(indoor), hp_on, fireplace_on)

    def _decay_if_stale(self, now: float) -> None:
        last_valid = self.state.get("last_valid_ts")
        stale_s = float(config.TRAJECTORY_BIAS_STALE_H) * 3600.0
        if last_valid is None or now - last_valid <= stale_s:
            self.state["last_decay_ts"] = now
            return
        last_decay = self.state.get("last_decay_ts") or now
        dt_h = max(0.0, (now - last_decay) / 3600.0)
        tau = max(0.5, float(config.TRAJECTORY_BIAS_DECAY_TAU_H))
        self.state["delta_eq_k"] = self.delta_est * math.exp(-dt_h / tau)
        self.state["last_decay_ts"] = now

    def _window_stats(self, t0: float, t1: float, outlet: float) -> Dict[str, Any]:
        window = [o for o in self.state["obs"] if t0 <= o[0] <= t1]
        hp_frac = (sum(o[2] for o in window) / len(window)) if window else 0.0
        fireplace = any(o[3] for o in window)
        devs = [abs(s[1] - outlet) for s in self.state["setpoints"] if t0 <= s[0] <= t1]
        dev = (sum(devs) / len(devs)) if devs else 0.0
        times = sorted([t0, t1] + [o[0] for o in window])
        max_gap = max((b - a for a, b in zip(times, times[1:])), default=0.0)
        return {
            "blocked": any(t0 <= t <= t1 for t in self.state["blocked"]),
            "setpoint_peak": max(devs, default=0.0),
            "hp_frac": hp_frac,
            "fireplace": fireplace,
            "setpoint_dev": dev,
            "max_gap_s": max_gap,
        }

    def _resolve_due(self, now: float) -> int:
        alpha = float(config.TRAJECTORY_BIAS_ALPHA)
        cap = float(config.TRAJECTORY_BIAS_CAP_K)
        fit_lead = fit_lead_key()
        # Minimum spacing between the starts of two fitted windows.  The old
        # rule (no overlap) allowed one fit per lead time, i.e. one per hour,
        # which needs ~5 h to absorb a level error.
        spacing_s = min(
            float(fit_lead), max(0.0, float(config.TRAJECTORY_BIAS_FIT_SPACING_H))
        ) * 3600.0
        lead_s = float(fit_lead) * 3600.0
        count = 0
        keep: List[Dict[str, Any]] = []
        for pend in sorted(self.state["pending"], key=lambda p: p.get("ts", 0.0)):
            open_leads = list(pend.get("open", []))
            still_open: List[str] = []
            for lead_key in open_leads:
                due = pend["ts"] + float(lead_key) * 3600.0
                if now < due - 1.0:
                    still_open.append(lead_key)
                    continue
                actual = interpolate_obs(self.state["obs"], due)
                if actual is None:
                    if now - due > MAX_OBS_GAP_S:
                        self._log_resolved(pend, lead_key, None, "no_observation", None, None)
                        count += 1
                    else:
                        still_open.append(lead_key)
                    continue
                count += 1
                raw = _num(pend["raw"].get(lead_key))
                sens = _num((pend.get("sens") or {}).get(lead_key))
                stats = self._window_stats(pend["ts"], due, pend["outlet"])
                skip = None
                hp_off = stats["hp_frac"] < MIN_HP_FRACTION
                target = _num(pend.get("target"))
                cooling = bool(
                    hp_off
                    and raw is not None
                    and target is not None
                    and actual <= target - HP_OFF_MIN_DEFICIT_K + 1e-9
                    and actual < min(raw, _num(pend.get("T0")) or actual)
                )
                if not pend.get("valid", False):
                    skip = pend.get("why") or "invalid_at_creation"
                elif raw is None:
                    skip = "no_raw"
                elif stats["fireplace"]:
                    skip = "fireplace"
                elif stats["blocked"]:
                    skip = "blocked"
                elif stats["max_gap_s"] > MAX_WINDOW_GAP_S:
                    skip = "obs_gap"
                elif hp_off and not cooling:
                    skip = "hp_off"
                elif (
                    stats["setpoint_dev"] > MAX_SETPOINT_DEV_K
                    or stats["setpoint_peak"] > MAX_SETPOINT_PEAK_DEV_K
                ):
                    skip = "setpoint_changed"
                delta_before = self.delta_est
                delta_meas = None
                used_in_fit = False
                if skip is None and lead_key == fit_lead:
                    if sens is None or abs(sens) < MIN_SENSITIVITY:
                        skip = "low_sensitivity"
                    # Overlapping windows share most of their data: only a
                    # window starting at least TRAJECTORY_BIAS_FIT_SPACING_H
                    # after the last fitted one is learned (spacing = lead
                    # means no overlap).  Unnoticed cooling must act quickly:
                    # every such window counts with the full weight.
                    elif cooling or pend["ts"] >= (
                        self.state["last_fit_end"] or 0.0
                    ) - lead_s + spacing_s - 1.0:
                        self.state["delta_eq_k"], delta_meas = update_offset(
                            delta_before, self.n_fit, actual - raw, sens,
                            alpha, cap, weighted=not cooling,
                        )
                        self.state["n_fit"] = self.n_fit + 1
                        self.state["last_valid_ts"] = now
                        if not cooling:
                            self.state["last_fit_end"] = due
                        used_in_fit = True
                self._log_resolved(
                    pend, lead_key, actual, skip, delta_meas, used_in_fit,
                    stats=stats, delta_before=delta_before, cooling=cooling,
                )
            if still_open and now - pend["ts"] <= MAX_AGE_S:
                pend["open"] = still_open
                keep.append(pend)
        self.state["pending"] = keep
        return count

    def _log_resolved(
        self,
        pend: Dict[str, Any],
        lead_key: str,
        actual: Optional[float],
        skip: Optional[str],
        delta_meas: Optional[float],
        used_in_fit: Optional[bool],
        stats: Optional[Dict[str, Any]] = None,
        delta_before: Optional[float] = None,
        cooling: bool = False,
    ) -> None:
        raw = _num(pend["raw"].get(lead_key))
        corr = _num((pend.get("corr") or {}).get(lead_key))
        due = pend["ts"] + float(lead_key) * 3600.0
        self._log(
            {
                "v": SCHEMA_VERSION,
                "type": "resolved",
                "ts": self._iso(due),
                "made_ts": self._iso(pend["ts"]),
                "cycle": pend.get("cycle"),
                "lead_h": float(lead_key),
                "T0": _r(pend.get("T0")),
                "outlet": _r(pend.get("outlet"), 2),
                "actual": _r(actual),
                "raw": _r(raw),
                "corr": _r(corr),
                "e_raw": _r(None if actual is None or raw is None else actual - raw),
                "e_corr": _r(None if actual is None or corr is None else actual - corr),
                "sens": _r((pend.get("sens") or {}).get(lead_key)),
                "delta_at_pred": _r(pend.get("delta_used")),
                "delta_meas": _r(delta_meas),
                "eligible": skip is None,
                "skip_reason": skip,
                "used_in_fit": bool(used_in_fit),
                "hp_off_cooling": cooling,
                "regime": pend.get("feat"),
                "hp_frac": _r((stats or {}).get("hp_frac"), 2),
                "max_gap_min": _r(((stats or {}).get("max_gap_s") or 0.0) / 60.0, 1) if stats else None,
                "setpoint_dev": _r((stats or {}).get("setpoint_dev"), 2),
                "delta_before": _r(delta_before),
                "delta_after": _r(self.delta_est),
                "n_fit": self.n_fit,
            }
        )

    # -- cycle end: store prediction, log, what-if --------------------------
    def _regime_features(
        self, now: float, outlet: Optional[float], info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Context that explains dynamic (non-level) prediction errors.

        d_outlet_60: published outlet now minus ~60 min ago (setpoint shift).
        sp_age_min: minutes since the last outlet step >= SETPOINT_STEP_K.
        """
        sps = sorted(self.state["setpoints"], key=lambda x: x[0])
        d60 = None
        if outlet is not None and sps:
            ref = min(sps, key=lambda x: abs(x[0] - (now - 3600.0)))
            if abs(ref[0] - (now - 3600.0)) <= 900.0:
                d60 = outlet - ref[1]
        age = None
        chain = sps + ([[now, outlet]] if outlet is not None else [])
        for a, b in zip(reversed(chain[:-1]), reversed(chain[1:])):
            if abs(b[1] - a[1]) >= SETPOINT_STEP_K:
                age = (now - b[0]) / 60.0
                break
        return {
            "trend60": _r(_num(info.get("trend60"))),
            "pv_now": _r(_num(info.get("pv_now")), 0),
            "d_outlet_60": _r(d60, 2),
            "sp_age_min": _r(age, 0),
        }

    def record_cycle(
        self,
        now: float,
        sim: Optional[Dict[str, Any]],
        info: Dict[str, Any],
    ) -> None:
        """Store raw prediction for later resolution and write the cycle row."""
        mode = str(config.TRAJECTORY_BIAS_MODE)
        outlet = _num(info.get("outlet_published"))
        t0 = _num(info.get("indoor"))
        used = self.delta_used()
        row: Dict[str, Any] = {
            "v": SCHEMA_VERSION,
            "type": "cycle",
            "ts": self._iso(now),
            "cycle": info.get("cycle"),
            "bias_mode": mode,
            "delta_est": _r(self.delta_est),
            "delta_used": _r(used),
            "n_fit": self.n_fit,
            "indoor": _r(t0),
            "target": _r(_num(info.get("target"))),
            "adj_target": _r(_num((sim or {}).get("target"))),
            "trend60": _r(_num(info.get("trend60"))),
            "outdoor": _r(_num(info.get("outdoor")), 2),
            "pv_now": _r(_num(info.get("pv_now")), 0),
            "inlet": _r(_num(info.get("inlet")), 2),
            "delta_t": _r(_num(info.get("delta_t")), 2),
            "hp_on": bool(info.get("hp_on")),
            "fireplace": bool(info.get("fireplace_on")),
            "outlet_published": _r(outlet, 2),
            "outlet_calc": _r(_num(info.get("outlet_calc")), 2),
            "params": info.get("params"),
        }
        feat = self._regime_features(now, outlet, info)
        row["d_outlet_60"] = feat["d_outlet_60"]
        row["sp_age_min"] = feat["sp_age_min"]
        if outlet is not None:
            self.state["setpoints"].append([float(now), float(outlet)])

        if not sim or outlet is None or t0 is None:
            row["skipped"] = "no_simulator" if not sim else "missing_input"
            self._log(row)
            return

        try:
            simulate: SimulateFn = sim["simulate"]
            step_min = float(sim["step_min"])
            raw_traj = simulate(outlet, 0.0)
            corr_traj = simulate(outlet, used)
            probe_traj = simulate(outlet, PROBE_K)
            raw = lead_values(t0, raw_traj, step_min)
            corr = lead_values(t0, corr_traj, step_min)
            probe = lead_values(t0, probe_traj, step_min)
            sens = {
                k: (probe[k] - raw[k]) / PROBE_K for k in raw if k in probe
            }
            if not info.get("applied", True):
                valid, why = False, "not_applied"
            elif info.get("fireplace_on"):
                valid, why = False, "fireplace"
            else:
                valid, why = True, None
            row.update(
                {
                    "horizon_h": _r(len(raw_traj) * step_min / 60.0, 2),
                    "raw": {k: _r(v) for k, v in raw.items()},
                    "corr": {k: _r(v) for k, v in corr.items()},
                    "sens": {k: _r(v) for k, v in sens.items()},
                    "valid": valid,
                    "why": why,
                }
            )
            if config.TRAJECTORY_BIAS_WHATIF:
                lo, hi = sim["bounds"]
                o_no, st_no = bisect_outlet(simulate, 0.0, sim["target"], lo, hi)
                if abs(used) < 1e-9:
                    o_yes, st_yes = o_no, st_no
                else:
                    o_yes, st_yes = bisect_outlet(simulate, used, sim["target"], lo, hi)
                row.update(
                    {
                        "outlet_no_bias": _r(o_no, 2),
                        "outlet_with_bias": _r(o_yes, 2),
                        "search_status": {"no_bias": st_no, "with_bias": st_yes},
                    }
                )
            self.state["pending"].append(
                {
                    "ts": float(now),
                    "cycle": info.get("cycle"),
                    "T0": t0,
                    "target": _num(info.get("target")),
                    "outlet": float(outlet),
                    "raw": {k: _r(v, 4) for k, v in raw.items()},
                    "corr": {k: _r(v, 4) for k, v in corr.items()},
                    "sens": {k: _r(v, 4) for k, v in sens.items()},
                    "delta_used": used,
                    "feat": feat,
                    "valid": valid,
                    "why": why,
                    "open": sorted(raw.keys(), key=float),
                }
            )
            # bound state size
            self.state["pending"] = self.state["pending"][-60:]
        except Exception as exc:
            row["skipped"] = f"simulation_failed: {exc}"
        self._log(row)


# ---------------------------------------------------------------------------
# Module-level helpers used by cycle_routes
# ---------------------------------------------------------------------------
_TRACKERS: Dict[str, TrajectoryBiasTracker] = {}


def default_log_path(state_manager: Any) -> Optional[str]:
    """JSONL log next to the unified thermal state file."""
    explicit = str(getattr(config, "TRAJECTORY_BIAS_LOG_FILE", "") or "")
    if explicit:
        return explicit
    state_file = getattr(state_manager, "state_file", None)
    # (MagicMock also satisfies os.PathLike, so test the concrete types)
    if not isinstance(state_file, (str, PurePath)) or not str(state_file):
        return None
    return os.path.join(os.path.dirname(str(state_file)) or ".", LOG_FILE_NAME)


def get_tracker(state_manager: Any) -> TrajectoryBiasTracker:
    """One tracker per state file (heating / cooling / shadow files differ)."""
    key = str(getattr(state_manager, "state_file", id(state_manager)))
    tracker = _TRACKERS.get(key)
    if tracker is None or tracker.state_manager is not state_manager:
        tracker = TrajectoryBiasTracker(state_manager)
        _TRACKERS[key] = tracker
    return tracker
