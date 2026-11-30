"""Two-node (room + screed) grey-box model "P3b".

Energy balance in kW / kWh / K::

    Cs * dTs/dt = P - (Ts - Tr) / R
    Cr * dTr/dt = (Ts - Tr) / R - U * (Tr - Ta) + gains

    gains = gpv * PV_kW * (1 - bl * sun_protection) + gfp * fireplace + q0 + qd

``P`` is the heat delivered into the floor loop.  The state observer uses the
measured thermal power; planning uses the heating circuit:
``P = eta * m_cp * max(0, outlet - Ts)`` (capped at ``p_max``) while the heat
pump heats.  ``Ts`` is the effective screed temperature; while the loop
circulates the return temperature is ``Ts - s0``.

The model was identified on 1 Oct - 30 Nov 2026 data (fit on October to
10 Nov, validated 10-30 Nov).  It is about seven times slower than the legacy
trajectory model and matches the measured response: +2 K supply raises the
room by +0.2 K only after ~8 h.  Defaults = output of
scripts/fit_two_node_from_csv.py on that data.

Everything here is pure (no Home Assistant / config access in the maths) and
works with scalars and numpy arrays (time on the last axis), so the CSV fit
script, the live observer and the shadow controllers share one implementation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, Optional, Tuple

import numpy as np

STEP_H = 10.0 / 60.0
# Specific heat of water [kJ/(kg K)] / 60 s -> kW per (l/min * K)
_KW_PER_LPM_K = 4.186 / 60.0


@dataclass(frozen=True)
class TwoNodeParams:
    """Physical parameters of the two-node model."""

    cr: float = 24.4607      # room / building capacity [kWh/K]
    cs: float = 4.2857       # screed capacity [kWh/K]
    r: float = 1.1068        # screed -> room resistance [K/kW]
    u: float = 0.1307        # heat loss to outside [kW/K]
    gpv: float = 0.7783      # room heat per kW PV [kW/kW]
    bl: float = 0.3819       # share of PV heat removed by sun protection
    gfp: float = 1.1828       # fireplace heat into the room [kW]
    q0: float = 0.1521       # internal gains [kW]
    s0: float = 0.4722       # screed minus return temperature [K]
    eta: float = 1.0        # loop effectiveness (Kw = eta * m_cp)
    flow_lpm: float = 13.2  # heating circuit flow [l/min]
    p_max: float = 8.0      # maximum heat pump output [kW]

    @property
    def m_cp(self) -> float:
        return max(0.0, self.flow_lpm) * _KW_PER_LPM_K

    @property
    def kw(self) -> float:
        """Water -> screed conductance [kW/K]."""
        return self.eta * self.m_cp

    def with_flow(self, flow_lpm: Optional[float]) -> "TwoNodeParams":
        try:
            flow = float(flow_lpm)
        except (TypeError, ValueError):
            return self
        if not np.isfinite(flow) or flow <= 0.5:
            return self
        return replace(self, flow_lpm=flow)

    def valid(self) -> bool:
        return all(
            np.isfinite(v) for v in asdict(self).values()
        ) and min(self.cr, self.cs, self.r, self.u) > 0

    def as_dict(self) -> Dict[str, float]:
        return {k: float(v) for k, v in asdict(self).items()}


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def gains_kw(
    p: TwoNodeParams,
    pv_kw: Any = 0.0,
    sun_protection: Any = 0.0,
    fireplace: Any = 0.0,
    disturbance_kw: Any = 0.0,
) -> Any:
    """Non-HVAC heat into the room [kW]."""
    return (
        p.gpv * np.asarray(pv_kw, dtype=float)
        * (1.0 - p.bl * np.asarray(sun_protection, dtype=float))
        + p.gfp * np.asarray(fireplace, dtype=float)
        + p.q0
        + np.asarray(disturbance_kw, dtype=float)
    )


def planned_power(p: TwoNodeParams, outlet: Any, ts: Any, heating: Any = 1.0) -> Any:
    """Heat into the floor loop for a supply setpoint (planning model)."""
    power = p.kw * np.maximum(0.0, np.asarray(outlet, dtype=float) - ts)
    return np.minimum(power, p.p_max) * np.asarray(heating, dtype=float)


def step(
    p: TwoNodeParams, tr: Any, ts: Any, ta: Any, gain: Any, power: Any,
    dt_h: float = STEP_H,
) -> Tuple[Any, Any]:
    """One explicit Euler step (stable: fastest time constant ~2 h >> 10 min)."""
    q = (ts - tr) / p.r
    ts_new = ts + dt_h * (power - q) / p.cs
    tr_new = tr + dt_h * (q - p.u * (tr - ta) + gain) / p.cr
    return tr_new, ts_new


def simulate(
    p: TwoNodeParams,
    tr0: Any,
    ts0: Any,
    ta: Any,
    gain: Any,
    outlet: Any = None,
    power: Any = None,
    heating: Any = 1.0,
    dt_h: float = STEP_H,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate room and screed; arrays have time on the last axis.

    Either ``power`` (measured heat into the loop) or ``outlet`` (supply
    setpoint, planning model) drives the screed.  Returns the temperatures
    *after* each step.
    """
    ta = np.asarray(ta, dtype=float)
    gain = np.broadcast_to(np.asarray(gain, dtype=float), ta.shape)
    n = ta.shape[-1]
    if power is not None:
        power = np.broadcast_to(np.asarray(power, dtype=float), ta.shape)
    else:
        outlet = np.broadcast_to(np.asarray(outlet, dtype=float), ta.shape)
        heating = np.broadcast_to(np.asarray(heating, dtype=float), ta.shape)
    tr = np.asarray(tr0, dtype=float).copy()
    ts = np.asarray(ts0, dtype=float).copy()
    out_r = np.empty(ta.shape)
    out_s = np.empty(ta.shape)
    for k in range(n):
        pk = (
            power[..., k] if power is not None
            else planned_power(p, outlet[..., k], ts, heating[..., k])
        )
        tr, ts = step(p, tr, ts, ta[..., k], gain[..., k], pk, dt_h)
        out_r[..., k] = tr
        out_s[..., k] = ts
    return out_r, out_s


# ---------------------------------------------------------------------------
# Steady state
# ---------------------------------------------------------------------------
def steady_state(
    p: TwoNodeParams, target: float, ta: float, gain: float
) -> Dict[str, float]:
    """Screed temperature, loop power and supply that hold ``target``."""
    power = p.u * (target - ta) - gain
    ts = target + power * p.r
    outlet = ts + max(0.0, power) / p.kw if p.kw > 0 else float("nan")
    return {"power_kw": power, "slab": ts, "outlet": outlet}


def step_response(
    p: TwoNodeParams, d_outlet: float, ta: float = 0.0, tr0: float = 22.2,
    hours: float = 24.0,
) -> np.ndarray:
    """Room temperature change after a supply step from steady state."""
    ss = steady_state(p, tr0, ta, p.q0)
    n = int(round(hours / STEP_H))
    ta_arr = np.full(n, ta)
    base, _ = simulate(p, tr0, ss["slab"], ta_arr, p.q0, outlet=ss["outlet"])
    moved, _ = simulate(p, tr0, ss["slab"], ta_arr, p.q0, outlet=ss["outlet"] + d_outlet)
    return moved - base


def hourly_to_steps(values_hourly: Any, n_steps: int, step_h: float = STEP_H) -> np.ndarray:
    """Interpolate an hourly series (index 0 = now) onto the simulation grid.

    Step ``k`` describes the interval ending at ``(k + 1) * step_h``; values
    beyond the last hour are held.
    """
    vals = np.asarray(values_hourly, dtype=float)
    if vals.size == 0:
        return np.zeros(n_steps)
    if vals.size == 1:
        return np.full(n_steps, float(vals[0]))
    t = (np.arange(n_steps) + 0.5) * step_h
    return np.interp(t, np.arange(vals.size), vals)
