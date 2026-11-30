"""Stabilisation helpers for the outlet temperature search.

With an inert underfloor slab the 4 h trajectory end temperature is nearly
flat in the outlet temperature (sensitivity S = dT_end/dT_outlet of a few
hundredths K/K).  The zero crossing of the end error is then ill-conditioned
and tiny input noise moves it by several Kelvin.  These pure helpers
regularise such searches towards the learned physical equilibrium outlet
(``building_curve.base_outlet_temp``) and make the cycle-to-cycle limits
demand-aware.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, Iterable, Optional

from .building_curve import base_outlet_temp

LOGGER = logging.getLogger(__name__)


def has_heat_demand(
    current_indoor: float,
    target_indoor: float,
    trend_60m: Optional[float],
    deficit_k: float,
    trend_threshold: float,
) -> bool:
    """True when the room is below target or is falling towards it."""
    deficit = float(target_indoor) - float(current_indoor)
    try:
        trend = float(trend_60m) if trend_60m is not None else 0.0
    except (TypeError, ValueError):
        trend = 0.0
    demand = deficit > deficit_k or (
        trend < -trend_threshold and deficit > -deficit_k
    )
    LOGGER.debug(
        "Heat demand=%s (deficit=%.2f K, trend60m=%.2f K/h)", demand, deficit, trend
    )
    return demand


def reference_outlet(
    outdoor_temp: float,
    target_indoor: float,
    heat_loss_coefficient: float,
    outlet_effectiveness: float,
    lower: float,
    upper: float,
    delta_t_floor: float = 0.0,
    eq_bias_k: float = 0.0,
) -> Optional[float]:
    """Learned base-curve outlet clamped to the active search bounds.

    The trajectory simulation does not heat the room with the supply
    temperature itself but with the mean loop water temperature
    ``(outlet + T_slab) / 2``.  In steady state the slab (return) settles at
    ``outlet - delta_t_floor``, so the effective temperature is
    ``outlet - delta_t_floor / 2``.  The learned level offset ``eq_bias_k`` is
    added to the simulated equilibrium as well.  Both are applied here so the
    reference is the steady-state outlet of the *same* model the search uses;
    without them the reference sits ``delta_t_floor / 2`` (plus bias) too low
    and the band caps the outlet below the physically required value.
    """
    try:
        half_spread = max(0.0, float(delta_t_floor or 0.0)) / 2.0
        bias = float(eq_bias_k or 0.0)
        if not (math.isfinite(half_spread) and math.isfinite(bias)):
            half_spread, bias = 0.0, 0.0
        effective = base_outlet_temp(
            float(outdoor_temp),
            float(target_indoor) - bias,
            float(heat_loss_coefficient),
            float(outlet_effectiveness),
        )
    except (TypeError, ValueError):
        return None
    if effective is None or not math.isfinite(effective):
        LOGGER.debug(
            "Reference outlet unavailable (base curve returned %s)", effective
        )
        return None
    ref = effective + half_spread
    clamped = min(upper, max(lower, ref))
    LOGGER.debug(
        "Reference outlet %.2f C (base %.2f + half loop spread %.2f, "
        "bias %+.2f K, bounds %.1f-%.1f)",
        clamped, effective, half_spread, bias, lower, upper,
    )
    return clamped


def reference_band(demand: bool, base_k: float, demand_extra_k: float) -> float:
    """Allowed deviation from the reference; wider with proven demand."""
    return base_k + (demand_extra_k if demand else 0.0)


def pick_regularized(
    candidates: Iterable[Dict[str, Any]],
    reference: float,
    lam: float,
    lower: float,
    upper: float,
) -> Optional[Dict[str, Any]]:
    """Best candidate by ``score + lam * (outlet - reference)^2``.

    Only candidates inside ``[lower, upper]`` are considered.  The raw
    ``score`` already measures comfort error in K, so ``lam`` is the comfort
    error (K) tolerated per K² of deviation from the reference.
    """
    best = None
    best_value = math.inf
    for cand in candidates:
        outlet = cand["outlet"]
        if outlet < lower - 1e-9 or outlet > upper + 1e-9:
            continue
        value = cand["score"] + lam * (outlet - reference) ** 2
        if value < best_value:
            best, best_value = cand, value
    if best is not None:
        LOGGER.debug(
            "Regularised pick: outlet %.2f (score %.3f, ref %.2f, lambda %.4f)",
            best["outlet"], best["score"], reference, lam,
        )
    return best


def slew_limit(
    max_change: float,
    calm_limit: float,
    demand: bool,
    target_jump: bool,
) -> float:
    """Per-cycle setpoint change limit; relaxed on demand or target jumps."""
    if demand or target_jump:
        return max_change
    limit = min(max_change, calm_limit)
    LOGGER.debug("Calm slew limit %.2f K (default %.2f K)", limit, max_change)
    return limit
