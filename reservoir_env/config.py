"""
ReservoirConfig — complete, user-overridable configuration for the environment.

Monthly distribution params allow seasonal variation in rainfall and demand.
month ∈ {1 … 12}  maps to  [(mu_res0, sigma_res0), ..., (mu_resN, sigma_resN)].
All distributions are Normal(mu, sigma) truncated to [0, ∞).
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ReservoirConfig:
    # ── Core system ────────────────────────────────────────────────────────────
    n_reservoirs: int
    """Number of reservoirs in the network."""

    capacities: List[float]
    """Maximum storage capacity for each reservoir. Shape: (n,)."""

    # ── Cost structure ─────────────────────────────────────────────────────────
    transfer_cost_matrix: List[List[float]]
    """
    Per-unit transfer cost from reservoir i to j.
    Shape: (n, n).  Diagonal must be 0.  Units: cost per gallon.
    """

    penalty_shortage: List[float]
    """Per-unit shortage penalty per reservoir. Mild — typically 1.0."""

    penalty_overflow: List[float]
    """Per-unit overflow penalty per reservoir. Severe — typically 10× shortage."""

    # ── Seasonal stochastic distributions ─────────────────────────────────────
    rain_monthly_params: Dict[int, List[Tuple[float, float]]]
    """
    Monthly rainfall parameters.
    Format: {month: [(mu_r0, sigma_r0), ..., (mu_rN, sigma_rN)]}
    month ∈ {1, …, 12}.  Sampled from Normal(mu, sigma) truncated at 0.
    """

    demand_monthly_params: Dict[int, List[Tuple[float, float]]]
    """
    Monthly demand parameters.
    Format: {month: [(mu_d0, sigma_d0), ..., (mu_dN, sigma_dN)]}
    month ∈ {1, …, 12}.  Sampled from Normal(mu, sigma) truncated at 0.
    """

    # ── Optional settings ──────────────────────────────────────────────────────
    initial_storage: Optional[List[float]] = None
    """Starting storage per reservoir.  Defaults to 50 % of capacity."""

    max_transfer_per_pair: float = 5.0
    """Maximum units transferable per (i → j) pair per step."""

    seed: int = 42
    """Global random seed for reproducibility."""

    # ── Drought event (optional, used by Task 3) ──────────────────────────────
    drought_start_day: Optional[int] = None
    """Day on which drought begins (inclusive, 1-indexed).  None = no drought."""

    drought_end_day: Optional[int] = None
    """Day on which drought ends (inclusive, 1-indexed)."""

    drought_rain_scale: float = 0.1
    """Multiplier applied to rain mu during drought period."""

    drought_demand_scale: float = 1.5
    """Multiplier applied to demand mu during drought period."""

    # ── Validation ─────────────────────────────────────────────────────────────
    def __post_init__(self) -> None:
        n = self.n_reservoirs
        assert n >= 1, "Need at least 1 reservoir."
        assert len(self.capacities) == n, \
            f"capacities must have {n} elements, got {len(self.capacities)}."
        assert len(self.transfer_cost_matrix) == n and \
               all(len(r) == n for r in self.transfer_cost_matrix), \
            "transfer_cost_matrix must be n×n."
        assert len(self.penalty_shortage) == n, "penalty_shortage must have n elements."
        assert len(self.penalty_overflow) == n, "penalty_overflow must have n elements."
        assert all(m in self.rain_monthly_params for m in range(1, 13)), \
            "rain_monthly_params must contain keys 1 … 12."
        assert all(m in self.demand_monthly_params for m in range(1, 13)), \
            "demand_monthly_params must contain keys 1 … 12."
        assert all(len(v) == n for v in self.rain_monthly_params.values()), \
            "Each month's rain params must have n_reservoirs entries."
        assert all(len(v) == n for v in self.demand_monthly_params.values()), \
            "Each month's demand params must have n_reservoirs entries."

    # ── Convenience array accessors ────────────────────────────────────────────
    @property
    def capacities_array(self) -> np.ndarray:
        return np.array(self.capacities, dtype=float)

    @property
    def cost_matrix_array(self) -> np.ndarray:
        return np.array(self.transfer_cost_matrix, dtype=float)

    @property
    def penalty_shortage_array(self) -> np.ndarray:
        return np.array(self.penalty_shortage, dtype=float)

    @property
    def penalty_overflow_array(self) -> np.ndarray:
        return np.array(self.penalty_overflow, dtype=float)

    def default_initial_storage(self) -> List[float]:
        return [c * 0.5 for c in self.capacities]

    def is_drought_day(self, day: int) -> bool:
        """True if `day` falls within the configured drought period."""
        if self.drought_start_day is None or self.drought_end_day is None:
            return False
        return self.drought_start_day <= day <= self.drought_end_day


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: build monthly params from a base + seasonal multipliers
# ─────────────────────────────────────────────────────────────────────────────

def build_monthly_params(
    base_params: List[Tuple[float, float]],
    seasonal_multipliers: Optional[Dict[int, float]] = None,
) -> Dict[int, List[Tuple[float, float]]]:
    """
    Convenience function for constructing monthly distribution tables.

    Args:
        base_params: list of (mu, sigma) — one per reservoir.
        seasonal_multipliers: {month: scale_on_mu}.  Missing months default to 1.0.

    Returns:
        Dict mapping month (1–12) → [(mu_i, sigma_i) for each reservoir].

    Example::

        rain_monthly_params = build_monthly_params(
            base_params=[(0.8, 0.5), (1.0, 0.6), (0.5, 0.4)],
            seasonal_multipliers={5: 2.5, 6: 3.0, 7: 2.8, 8: 2.0},  # monsoon
        )
    """
    if seasonal_multipliers is None:
        seasonal_multipliers = {}
    result: Dict[int, List[Tuple[float, float]]] = {}
    for m in range(1, 13):
        scale = seasonal_multipliers.get(m, 1.0)
        result[m] = [(max(0.0, mu * scale), sigma) for mu, sigma in base_params]
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Helper: build monthly params from exact tuples for all reservoirs
# ─────────────────────────────────────────────────────────────────────────────

def build_exact_monthly_params(
    monthly_tuples: Dict[int, Tuple[float, float]],
    n_reservoirs: int
) -> Dict[int, List[Tuple[float, float]]]:
    """
    Constructs the distribution table duplicating the same tuple across all reservoirs.
    """
    return {m: [monthly_tuples[m]] * n_reservoirs for m in range(1, 13)}


_RAIN_MONTHLY: Dict[int, Tuple[float, float]] = {
    1: (1.0, 0.5),   2: (1.5, 0.8),   3: (3.0, 1.5),
    4: (5.0, 2.5),   5: (10.0, 5.0),  6: (25.0, 10.0),
    7: (30.0, 12.0), 8: (28.0, 11.0), 9: (20.0, 9.0),
    10: (15.0, 7.0), 11: (10.0, 5.0), 12: (3.0, 1.5),
}

_DEMAND_MONTHLY: Dict[int, Tuple[float, float]] = {
    1: (15.0, 3.0),  2: (18.0, 4.0),  3: (22.0, 5.0),
    4: (25.0, 6.0),  5: (28.0, 7.0),  6: (20.0, 5.0),
    7: (18.0, 4.0),  8: (18.0, 4.0),  9: (20.0, 5.0),
    10: (22.0, 5.0), 11: (20.0, 4.0), 12: (16.0, 3.0),
}


DEFAULT_CONFIG = ReservoirConfig(
    n_reservoirs=3,
    capacities=[10.0, 10.0, 10.0],
    transfer_cost_matrix=[
        [0.0, 0.3, 0.8],
        [0.3, 0.0, 0.5],
        [0.8, 0.5, 0.0],
    ],
    penalty_shortage=[1.0,  1.0,  1.0],
    penalty_overflow=[1.0, 1.0, 1.0],
    rain_monthly_params=build_exact_monthly_params(_RAIN_MONTHLY, 3),
    demand_monthly_params=build_exact_monthly_params(_DEMAND_MONTHLY, 3),
    max_transfer_per_pair=5.0,
    seed=42,
)
