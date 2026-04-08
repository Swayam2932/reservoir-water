"""
Stochastic sampling for rainfall and demand.

Both use Normal(mu, sigma) distributions truncated at 0 (no negative values).
The month parameter selects the appropriate seasonal distribution from the config.
During drought events, the environment passes scaled parameters directly.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import truncnorm


class StochasticSampler:
    """Samples rainfall and demand from month-aware truncated Normal distributions."""

    def __init__(self, config, rng: np.random.Generator) -> None:
        self._config = config
        self._rng = rng

    def sample_rain(self, month: int, drought_scale: float = 1.0) -> np.ndarray:
        """
        Sample rainfall for each reservoir from Normal(mu, sigma) truncated at 0.

        Args:
            month: Calendar month (1–12).
            drought_scale: Multiplier on mu during drought (< 1 = less rain).

        Returns:
            np.ndarray of shape (n_reservoirs,) with non-negative rain values.
        """
        params = self._config.rain_monthly_params[month]
        return self._sample(params, scale_mu=drought_scale)

    def sample_demand(self, month: int, drought_scale: float = 1.0) -> np.ndarray:
        """
        Sample water demand for each reservoir from Normal(mu, sigma) truncated at 0.

        Args:
            month: Calendar month (1–12).
            drought_scale: Multiplier on mu during drought (> 1 = more demand).

        Returns:
            np.ndarray of shape (n_reservoirs,) with non-negative demand values.
        """
        params = self._config.demand_monthly_params[month]
        return self._sample(params, scale_mu=drought_scale)

    def _sample(
        self,
        params: list,
        scale_mu: float = 1.0,
    ) -> np.ndarray:
        """
        Sample from truncated Normal for each reservoir.

        For Normal(mu, sigma) truncated to [0, ∞):
            a = (0 − mu) / sigma   (lower clip in standard-normal space)
            b = +∞
            X ~ truncnorm(a, +inf) * sigma + mu
        """
        out = np.empty(len(params))
        for i, (mu, sigma) in enumerate(params):
            effective_mu = mu * scale_mu
            if sigma <= 0 or effective_mu <= 0:
                out[i] = max(0.0, effective_mu)
                continue
            a = -effective_mu / sigma   # lower bound in standard-normal space
            out[i] = truncnorm.rvs(
                a, np.inf,
                loc=effective_mu,
                scale=sigma,
                random_state=self._rng,
            )
        return out

    def expected_rain(self, month: int) -> np.ndarray:
        """Mean of the truncated normal for the given month (used in forecast)."""
        params = self._config.rain_monthly_params[month]
        return np.array([self._truncated_mean(mu, sigma) for mu, sigma in params])

    def expected_demand(self, month: int) -> np.ndarray:
        """Mean of the truncated normal for the given month (used in forecast)."""
        params = self._config.demand_monthly_params[month]
        return np.array([self._truncated_mean(mu, sigma) for mu, sigma in params])

    @staticmethod
    def _truncated_mean(mu: float, sigma: float) -> float:
        """
        Analytical mean of Normal(mu, sigma) truncated to [0, ∞).

        E[X | X≥0] = mu + sigma * phi(−mu/sigma) / (1 − Φ(−mu/sigma))
        where phi = standard normal PDF, Φ = standard normal CDF.
        """
        from scipy.stats import norm
        if sigma <= 0:
            return max(0.0, mu)
        alpha = -mu / sigma
        phi_a   = norm.pdf(alpha)
        Phi_a   = norm.cdf(alpha)
        denom   = 1.0 - Phi_a
        if denom < 1e-10:
            return 0.0
        return mu + sigma * phi_a / denom
